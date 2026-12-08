"""Generate the paper's LaTeX tables and number macros from result files (no hand-copying).

Writes paper/generated/{tab_lp,tab_sources,tab_dims,tab_facts}.tex (tabular bodies) and
paper/generated/numbers.tex (\\newcommand macros for numbers quoted in the text).
Missing inputs are rendered as red placeholders so partial results still compile.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "generated")
os.makedirs(OUT, exist_ok=True)
DS = [("FB15k-237", "fb15k237"), ("WN18RR", "wn18rr")]
KINDS = [("tucker", "TuckER"), ("distmult", "DistMult (BN)"), ("complex", "ComplEx")]
MISSING = r"\textcolor{red}{?}"


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def f3(x, pct=False):
    if x is None:
        return MISSING
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def sci(x):
    if x is None:
        return MISSING
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


numbers = {}


def num(key, val):
    numbers[key] = val


# ------------------------------------------------------------------ Table: LP + exactness
rows, errs, nq = [], [], 0
for dname, ds in DS:
    for i, (k, label) in enumerate(KINDS):
        v = load(f"results/verify_{ds}_{k}.json")
        t = v["test_filtered"] if v else None
        e = v["exactness_abs_err"]["max"] if v else None
        if e is not None:
            errs.append(e)
        if v and k == "tucker":
            nq += t["n"]
        first = f"\\multirow{{3}}{{*}}{{{dname}}}" if i == 0 else ""
        cells = [f3(t[m]) if t else MISSING for m in ("MRR", "H@1", "H@3", "H@10")]
        rows.append(f"{first} & {label} & " + " & ".join(cells) + f" & {sci(e)} \\\\")
    rows.append("\\midrule")
open(os.path.join(OUT, "tab_lp.tex"), "w").write("\n".join(rows[:-1]) + "\n")
num("exactMaxErr", sci(max(errs)) if errs else MISSING)
num("nTestQueries", f"{nq:,}" if nq else MISSING)

# ------------------------------------------------------------------ Table: sources
rows = []
for dname, ds in DS:
    for i, (k, label) in enumerate(KINDS):
        s = load(f"results/sources/{ds}_{k}.json")
        first = dname if i == 0 else ""
        if not s:
            rows.append(f"{first} & {label.split(' ')[0]} & " + " & ".join([MISSING] * 11) + " \\\\")
            continue
        t1 = s["rank1"]
        no_bn = k == "complex"
        pct = lambda d, key: f"{100*d[key]:.0f}"  # noqa: E731
        cells = []
        for part in ("centred", "contrast"):
            d = t1[part]
            cells += [pct(d, "share_head"), "--" if no_bn else pct(d, "share_prior"),
                      "--" if no_bn else pct(d, "share_bias")]
        cells.append(f"{100*s['head_agnostic']['frac_rank1_preds_also_top1_without_head']:.0f}\\%")
        for c in ("1-1", "1-N", "N-1", "N-N"):
            x = s["by_category_rank1"].get(c)
            cells.append(f"{x['centred']['median_head_reliance']:.2f}" if x else "--")
        rows.append(f"{first} & {label.split(' ')[0]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
open(os.path.join(OUT, "tab_sources.tex"), "w").write("\n".join(rows[:-1]) + "\n")
for _, ds in DS:
    z, mref = load(f"results/sources/{ds}_tucker.json"), load(f"results/sources/{ds}_tucker_refmean.json")
    X = ds[:2]
    if z:
        c1, d1 = z["rank1"]["centred"], z["rank1"]["contrast"]
        v = z["validation"]
        num(f"{X}PriorSupported", f"{100*z['head_agnostic']['frac_rank1_preds_also_top1_without_head']:.0f}\\%")
        num(f"{X}CenHead", f"{100*c1['share_head']:.0f}\\%")
        num(f"{X}CenPrior", f"{100*c1['share_prior']:.0f}\\%")
        num(f"{X}CenBias", f"{100*c1['share_bias']:.0f}\\%")
        num(f"{X}ConHead", f"{100*d1['share_head']:.0f}\\%")
        num(f"{X}ConPrior", f"{100*d1['share_prior']:.0f}\\%")
        num(f"{X}ConMeanHead", f"{d1['mean'][0]:+.2f}")
        num(f"{X}ConMeanPrior", f"{d1['mean'][1]:+.2f}")
        num(f"{X}RawBiasShare", f"{100*z['all']['share_bias']:.0f}\\%")
        num(f"{X}BiasMean", f"{v['entity_level_Sbias_mean_sd'][0]:.1f}")
        num(f"{X}BiasSd", f"{v['entity_level_Sbias_mean_sd'][1]:.2f}")
        num(f"{X}RhoBiasDegEnt", f"{v['entity_level_spearman_Sbias_vs_train_degree']:.2f}")
        num(f"{X}RhoBiasDegTest", f"{v['spearman_centredSbias_vs_tail_degree']:.2f}")
        num(f"{X}RhoPriorDeg", f"{v['spearman_centredSprior_vs_rel_tail_degree']:.2f}")
    if z and mref:
        num(f"refSens{X.upper()}",
            f"centred head share of top-1 predictions {100*z['rank1']['centred']['share_head']:.0f}\\% (zero ref.) vs.\\ "
            f"{100*mref['rank1']['centred']['share_head']:.0f}\\% (mean ref.); prior-supported "
            f"{100*z['head_agnostic']['frac_rank1_preds_also_top1_without_head']:.0f}\\% vs.\\ "
            f"{100*mref['head_agnostic']['frac_rank1_preds_also_top1_without_head']:.0f}\\%")

for _, ds in DS:
    inv = load(f"results/invariance/{ds}_tucker.json")
    X = ds[:2]
    if inv:
        num(f"{X}InvMajority", f"{100*inv['frac_invariant_majority']:.0f}\\%")
        num(f"{X}InvNinety", f"{100*inv['frac_invariant_90']:.0f}\\%")
        num(f"{X}InvMedian", f"{100*inv['median_invariance']:.0f}\\%")
        if inv.get("invariance_given_prior_supported") is not None:
            num(f"{X}InvGivenPS", f"{100*inv['invariance_given_prior_supported']:.0f}\\%")
        if inv.get("invariance_given_head_reliant") is not None:
            num(f"{X}InvGivenHR", f"{100*inv['invariance_given_head_reliant']:.0f}\\%")
        if inv.get("agreement_prior_supported_vs_majority_invariant") is not None:
            num(f"{X}InvAgree", f"{100*inv['agreement_prior_supported_vs_majority_invariant']:.0f}\\%")

for _, ds in DS:
    X = ds[:2]
    for c in ("control", "control_s1"):
        f = load(f"results/necessity/{ds}/retrain_{c}_k0.json")
        if f:
            num(f"{X}Flips" + ("Seed" if c == "control_s1" else "Same"), str(sum(int(r > 1) for r in f["ranks"])))
    f = load(f"results/necessity/{ds}/retrain_Random_k1.json")
    if f:
        num(f"{X}FlipsRandom", str(sum(int(r > 1) for r in f["ranks"])))

# ------------------------------------------------------------------ Table: dimension deletion
METH = [("contrastive", "Exact contrastive (ours)"), ("exact", "Exact $C$ (ours)"),
        ("exact_abs", "Exact $|C|$"), ("Wr_mag", "$|w_r\\G|$ magnitude"),
        ("W_mag", "$|\\G|$ magnitude"), ("legacy_abs", "Legacy (axis-swapped) $|C|$"),
        ("random", "Random")]
dims = {ds: load(f"results/dim/{ds}_tucker/summary.json") for _, ds in DS}
rows = []
for m, label in METH:
    cells = []
    for _, ds in DS:
        s = dims[ds]
        if not s:
            cells += [MISSING] * 3
            continue
        core = s["core"]
        ks = core["k"]
        mm = core["methods"][m]
        sig = any(t["method"] == m and t["ref"] == "contrastive" and t["test"] == "wilcoxon_auc"
                  and t["p_holm"] < 0.05 for t in core.get("tests", []))
        for kk in (1000, 10000):
            cells.append(f3(mm["flip_rate"][ks.index(kk)]) if kk in ks else MISSING)
        cells.append(f3(mm["auc"][0]) + ("$^\\dagger$" if sig and m != "contrastive" else ""))
    rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    if m == "exact_abs":
        same = [dims[ds]["grad_methods_select_same_entries_as_exact"] for _, ds in DS if dims[ds]]
        frac = min(min(x.values()) for x in same) if same else None
        rows.append("Grad$\\times$Input / IG (prob.) & \\multicolumn{6}{c}{identical selections to "
                    "exact $C$ (Sect.~\\ref{sec:method}); verified on "
                    + (f"{100*frac:.0f}\\%" if frac is not None else MISSING) + " of queries} \\\\")
open(os.path.join(OUT, "tab_dims.tex"), "w").write("\n".join(rows) + "\n")
for _, ds in DS:
    s = dims[ds]
    if s:
        num(f"nTopOne{ds[:2].upper()}", f"{s['core']['n']:,}")

# ------------------------------------------------------------------ Table: facts (retraining)
# Predictions (of n) that lose rank 1 after removing each method's top-k head facts and
# retraining with the removal-invariant protocol. Significance: paired McNemar test against
# Random removal of the same k (Holm over the explanation methods per dataset and k).
import numpy as np  # noqa: E402
import sys as _sys  # noqa: E402
_sys.path.insert(0, ROOT)
from xtucker import stats as _st  # noqa: E402

FM = [("DAR", "DAR (ours)"), ("Kelpie", "Kelpie (re-impl.)"), ("CRIAGE", "CRIAGE (head side)"),
      ("TracIn", "TracIn ($\\ehv$)"), ("GradCos", "Gradient cosine")]
KS = (1, 3)


def _ranks(ds, meth, k):
    d = os.path.join(ROOT, f"results/necessity/{ds}")
    if not os.path.isdir(d):
        return None
    f = [x for x in os.listdir(d) if x.startswith(f"retrain_{meth}") and x.endswith(f"_k{k}.json")]
    return np.array(json.load(open(os.path.join(d, f[0])))["ranks"]) if f else None


expl_time = {}
for _, ds in DS:
    for f in glob.glob(os.path.join(ROOT, f"results/necessity/{ds}/expl_*.json")):
        j = json.load(open(f))
        name = j["method"].split("-")[0] if j["method"].startswith("DAR") else j["method"]
        expl_time.setdefault(name, []).append(j["sec_per_prediction"])

cell = {}
for _, ds in DS:
    for k in KS:
        ref = _ranks(ds, "Random", k)
        res = [(m, _ranks(ds, m, k)) for m, _ in FM]
        ok = [(m, r) for m, r in res if r is not None and ref is not None]
        ps = [_st.mcnemar(ref > 1, r > 1)[2] for _, r in ok]
        adj = dict(zip([m for m, _ in ok], _st.holm(ps))) if ps else {}
        for m, r in res:
            if r is None:
                cell[(ds, k, m)] = MISSING
            else:
                sig = m in adj and adj[m] < 0.05 and (r > 1).sum() > (ref > 1).sum()
                cell[(ds, k, m)] = f"{int((r > 1).sum())}" + ("$^\\dagger$" if sig else "")
        cell[(ds, k, "Random")] = f"{int((ref > 1).sum())}" if ref is not None else MISSING
    for c in ("control_s1",):
        r = _ranks(ds, c, 0)
        cell[(ds, 0, c)] = f"{int((r > 1).sum())}" if r is not None else MISSING

rows = []
for m, label in FM + [("Random", "Random (noise floor)")]:
    cells = [cell[(ds, k, m)] for _, ds in DS for k in KS]
    t = expl_time.get(m)
    cells.append(f"{sum(t)/len(t):.3f}" if t and m != "Random" else "--")
    if m == "Random":
        rows.append("\\midrule")
    rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
seed = [cell[(ds, 0, "control_s1")] for _, ds in DS]
rows.append("Other seed, nothing removed & \\multicolumn{2}{c}{" + seed[0] + "} & \\multicolumn{2}{c}{"
            + seed[1] + "} & -- \\\\")
open(os.path.join(OUT, "tab_facts.tex"), "w").write("\n".join(rows) + "\n")
for _, ds in DS:
    X = ds[:2]
    for k in KS:
        for m, _ in FM + [("Random", "")]:
            v = cell.get((ds, k, m))
            if v and v != MISSING:
                num(f"{X}Flips{m}K{'one' if k == 1 else 'three'}", v.split("$")[0])

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    for k, v in numbers.items():
        f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
print("wrote", OUT, "with", len(numbers), "number macros")
