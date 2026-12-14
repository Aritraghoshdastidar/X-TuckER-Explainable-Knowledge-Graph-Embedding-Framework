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
# Default reference = mean entity embedding ("entity_mean", files *_refent*). It is the only
# reference that exposes the entity-independent evidence of models without BN (ComplEx), and it
# agrees with the reference-free head-invariance test across the family. The zero reference is
# reported as a robustness check.
import numpy as _np  # noqa: E402

REF = "_refent"


def _agree(ds, k, ref=REF):
    """Prior support (from the decomposition) vs. reference-free head invariance, top-1 preds."""
    pz = os.path.join(ROOT, f"results/sources/{ds}_{k}{ref}_raw.npz")
    pi = os.path.join(ROOT, f"results/invariance/{ds}_{k}_per_query.npy")
    if not (os.path.exists(pz) and os.path.exists(pi)):
        return None
    z, inv = _np.load(pz), _np.load(pi)
    top1 = _np.where(z["ranks"] == 1)[0]
    v, ps = inv[top1], (z["agnostic_rank"] == 1)[top1]
    ok = ~_np.isnan(v)
    v, ps = v[ok], ps[ok]
    return {"ps": float(ps.mean()), "inv_major": float(_np.mean(v > 0.5)),
            "inv90": float(_np.mean(v >= 0.9)), "agree": float(_np.mean(ps == (v > 0.5))),
            "inv_ps": float(v[ps].mean()) if ps.any() else None,
            "inv_hr": float(v[~ps].mean()) if (~ps).any() else None, "n": int(ok.sum())}


P0 = lambda x: MISSING if x is None else f"{100*x:.0f}"  # noqa: E731
rows = []
for dname, ds in DS:
    for i, (k, label) in enumerate(KINDS):
        s = load(f"results/sources/{ds}_{k}{REF}.json")
        g = _agree(ds, k)
        first = dname if i == 0 else ""
        cells = []
        undef = lambda x: "--" if x is None else P0(x)  # noqa: E731  (empty stratum, e.g. no PS predictions)
        cells += [P0(g["ps"]), P0(g["inv_major"]), undef(g["inv_ps"]), undef(g["inv_hr"]), P0(g["agree"])] if g \
            else [MISSING] * 5
        if s:
            c1 = s["rank1"]["centred"]
            cells += [P0(c1["share_head"]), P0(c1["share_prior"]),
                      "--" if k == "complex" else P0(c1["share_bias"])]
        else:
            cells += [MISSING] * 3
        rows.append(f"{first} & {label.split(' ')[0]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
open(os.path.join(OUT, "tab_sources.tex"), "w").write("\n".join(rows[:-1]) + "\n")

for _, ds in DS:
    X = ds[:2]
    z0 = load(f"results/sources/{ds}_tucker.json")              # zero reference
    zr = load(f"results/sources/{ds}_tucker{REF}.json")         # default reference
    g, g0 = _agree(ds, "tucker"), _agree(ds, "tucker", "")
    if zr:
        c1 = zr["rank1"]["centred"]
        num(f"{X}CenHead", f"{100*c1['share_head']:.0f}\\%")
        num(f"{X}CenPrior", f"{100*c1['share_prior']:.0f}\\%")
        num(f"{X}CenBias", f"{100*c1['share_bias']:.0f}\\%")
        num(f"{X}RhoPriorDeg", f"{zr['validation']['spearman_centredSprior_vs_rel_tail_degree']:.2f}")
        for c in ("1-1", "1-N", "N-1", "N-N"):
            x = zr["by_category_rank1"].get(c)
            if x:
                num(f"{X}Rho{c.replace('-', '').replace('1', 'One').replace('N', 'N')}",
                    f"{x['centred']['median_head_reliance']:.2f}")
    if z0:
        v = z0["validation"]
        num(f"{X}RawBiasShare", f"{100*z0['all']['share_bias']:.0f}\\%")
        num(f"{X}BiasMean", f"{v['entity_level_Sbias_mean_sd'][0]:.1f}")
        num(f"{X}BiasSd", f"{v['entity_level_Sbias_mean_sd'][1]:.2f}")
        num(f"{X}RhoBiasDegEnt", f"{v['entity_level_spearman_Sbias_vs_train_degree']:.2f}")
        num(f"{X}RhoBiasDegTest", f"{v['spearman_centredSbias_vs_tail_degree']:.2f}")
    if g:
        num(f"{X}PriorSupported", f"{100*g['ps']:.0f}\\%")
        num(f"{X}InvMajority", f"{100*g['inv_major']:.0f}\\%")
        num(f"{X}InvNinety", f"{100*g['inv90']:.0f}\\%")
        num(f"{X}InvAgree", f"{100*g['agree']:.0f}\\%")
        if g["inv_ps"] is not None:
            num(f"{X}InvGivenPS", f"{100*g['inv_ps']:.0f}\\%")
        if g["inv_hr"] is not None:
            num(f"{X}InvGivenHR", f"{100*g['inv_hr']:.0f}\\%")
    if g and g0:
        num(f"refSens{X.upper()}", f"{100*g['ps']:.0f}\\% vs.\\ {100*g0['ps']:.0f}\\% prior-supported, "
            f"agreement with head invariance {100*g['agree']:.0f}\\% vs.\\ {100*g0['agree']:.0f}\\%")
# family-level agreement range (all models with results)
_ag = [x["agree"] for _, ds in DS for k, _ in KINDS if (x := _agree(ds, k))]
if _ag:
    num("agreeMin", f"{100*min(_ag):.0f}\\%"); num("agreeMax", f"{100*max(_ag):.0f}\\%")
_cz, _cr = _agree("fb15k237", "complex", ""), _agree("fb15k237", "complex")
if _cz and _cr:
    num("complexAgreeZero", f"{100*_cz['agree']:.0f}\\%"); num("complexAgreeMean", f"{100*_cr['agree']:.0f}\\%")
    num("complexInvMajority", f"{100*_cr['inv_major']:.0f}\\%")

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
        rows.append("Grad$\\times$Input / IG (prob.) & \\multicolumn{6}{c}{same entries as exact $C$ "
                    "(Sect.~\\ref{sec:method}) on "
                    + (f"{100*frac:.1f}\\%" if frac is not None else MISSING) + " of queries} \\\\")
open(os.path.join(OUT, "tab_dims.tex"), "w").write("\n".join(rows) + "\n")
for _, ds in DS:
    s = dims[ds]
    if s:
        X = ds[:2]
        ks, M = s["core"]["k"], s["core"]["methods"]
        for kk, tag in ((1000, "Thou"), (10000, "TenThou")):
            if kk in ks:
                j = ks.index(kk)
                for m in ("contrastive", "exact", "exact_abs", "Wr_mag", "W_mag", "legacy_abs", "random"):
                    num(f"{X}Dim{m.replace('_', '')}{tag}", f"{100*M[m]['flip_rate'][j]:.1f}\\%")
        v = s.get("ig_verification", [])
        if v:
            num(f"{X}nVerify", str(len(v)))
            num(f"{X}IGmaxRelErr", f"{max(x['ig_core']['rel_err'] for x in v):.0e}")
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
    # mirror facts: top-1 explained fact links the same (h, t) pair as the prediction (symmetric shortcut)
    pj = load(f"results/necessity/{ds}/predictions.json")
    if pj:
        P = pj["predictions"]
        mir = {}
        for m in [m for m, _ in FM] + ["Random"]:
            fn = "DAR-cos" if m == "DAR" else m
            ej = load(f"results/necessity/{ds}/expl_{fn}.json")
            if ej:
                E = ej["explanations"]
                mir[m] = [bool(e["facts"]) and e["facts"][0][0] == q["triple"][0] and e["facts"][0][2] == q["triple"][2]
                          for e, q in zip(E, P)]
        meth = [m for m, _ in FM if m in mir]
        if meth:
            c = [sum(mir[m]) for m in meth]
            num(f"{X}MirrorMin", str(min(c))); num(f"{X}MirrorMax", str(max(c)))
        if "Random" in mir:
            num(f"{X}MirrorRandom", str(sum(mir["Random"])))
        r = _ranks(ds, "DAR", 1)
        if "DAR" in mir and r is not None:
            mm = np.array(mir["DAR"])
            num(f"{X}MirrorDAR", str(int(mm.sum())))
            num(f"{X}MirrorDARflips", str(int((r[mm] > 1).sum())))
        rel = [q["triple"][1].replace("_reverse", "") for q in P]
        top, cnt = max(((x, rel.count(x)) for x in set(rel)), key=lambda z: z[1])
        num(f"{X}TopRelShare", str(cnt))
    # flips stratified by prior support (k=1), same prediction order as the retrain rank files
    sj = load(f"results/necessity/{ds}/summary.json")
    if sj and "per_prediction" in sj:
        psm = np.array(sj["per_prediction"]["prior_supported"], bool)
        num(f"{X}StratPS", str(int(psm.sum()))); num(f"{X}StratHR", str(int((~psm).sum())))
        for m in [m for m, _ in FM] + ["Random", "control_s1"]:
            r = _ranks(ds, m, 0 if m == "control_s1" else 1)
            if r is not None and len(r) == len(psm):
                tag = "Seed" if m == "control_s1" else m
                num(f"{X}Strat{tag}PS", str(int((r[psm] > 1).sum())))
                num(f"{X}Strat{tag}HR", str(int((r[~psm] > 1).sum())))
        for row in sj["table"]:
            if row["method"].startswith("DAR") and row["k"] == 1 and row.get("spearman_headreliance_ci"):
                rho, lo, hi = row["spearman_headreliance_ci"]
                num(f"{X}RhoRelianceDAR", f"{rho:.2f}")
                num(f"{X}RhoRelianceDARci", f"[{lo:.2f}, {hi:.2f}]")

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    for k, v in numbers.items():
        f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
print("wrote", OUT, "with", len(numbers), "number macros")
