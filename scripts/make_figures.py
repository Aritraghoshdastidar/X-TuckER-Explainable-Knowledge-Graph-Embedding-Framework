"""Paper figures from result files -> paper/generated/*.pdf

fig_reliance.pdf : flip rate after removing each method's k=1 explanation and retraining, split by
                   prior-supported vs. head-reliant predictions (both datasets).
fig_sources.pdf  : distribution of head reliance over all top-1 test predictions, per model.
fig_deletion.pdf : rank-flip deletion curves (core entries) for both datasets.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "generated")
os.makedirs(OUT, exist_ok=True)
DS = [("FB15k-237", "fb15k237"), ("WN18RR", "wn18rr")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def load(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- flips by prior support
# Fraction of explained predictions that lose rank 1 after removing each method's k=1
# explanation and retraining, split into prior-supported vs. head-reliant predictions.
METHODS = ["DAR", "Kelpie", "CRIAGE", "TracIn", "GradCos", "Random"]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
for ax, (name, ds) in zip(axes, DS):
    s = load(f"results/necessity/{ds}/summary.json")
    if not s or "per_prediction" not in s:
        ax.set_title(f"{name} (pending)"); continue
    ps = np.array(s["per_prediction"]["prior_supported"], bool)
    xs, a_ps, a_hr = [], [], []
    for meth in METHODS:
        f = [x for x in os.listdir(os.path.join(ROOT, f"results/necessity/{ds}"))
             if x.startswith(f"retrain_{meth}") and x.endswith("_k1.json")]
        if not f:
            continue
        R = np.array(load(f"results/necessity/{ds}/{f[0]}")["ranks"], float)
        xs.append(meth)
        a_ps.append(np.mean(R[ps] > 1) if ps.any() else np.nan)
        a_hr.append(np.mean(R[~ps] > 1) if (~ps).any() else np.nan)
    x = np.arange(len(xs))
    ax.bar(x - 0.2, a_hr, 0.4, color="0.25", label=f"head-reliant (n={int((~ps).sum())})")
    ax.bar(x + 0.2, a_ps, 0.4, color="0.75", label=f"prior-supported (n={int(ps.sum())})")
    ax.set_xticks(x, xs, rotation=30); ax.set_title(name)
axes[0].set_ylabel("flip rate after removal ($k{=}1$)")
[a.legend(frameon=False, fontsize=6.5) for a in axes if a.get_legend_handles_labels()[0]]
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_reliance.pdf")); plt.close(fig)

# ---------------------------------------------------------------- head reliance distributions
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True)
for ax, (name, ds) in zip(axes, DS):
    for kind, ls in (("tucker", "-"), ("distmult", "--"), ("complex", ":")):
        p = os.path.join(ROOT, f"results/sources/{ds}_{kind}_raw.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        top1 = z["ranks"] == 1
        if "C_head" in z:   # centred sources (ranking-relevant); see source_analysis.py
            hr = np.abs(z["C_head"]) / (np.abs(z["C_head"]) + np.abs(z["C_prior"]) + np.abs(z["C_bias"]))
        else:
            hr = np.abs(z["S_head"]) / (np.abs(z["S_head"]) + np.abs(z["S_prior"]) + np.abs(z["S_bias"]))
        ax.hist(hr[top1], bins=40, range=(0, 1), histtype="step", density=True, ls=ls, color="k",
                label={"tucker": "TuckER", "distmult": "DistMult", "complex": "ComplEx"}[kind])
    ax.set_title(name); ax.set_xlabel(r"head reliance $\rho$ (top-1 predictions)")
axes[0].set_ylabel("density")
[a.legend(frameon=False) for a in axes[:1] if a.get_legend_handles_labels()[0]]
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_sources.pdf")); plt.close(fig)

# ---------------------------------------------------------------- deletion curves
LAB = {"contrastive": "Contrastive (ours)", "exact": "Exact $C$ (ours)", "exact_abs": "Exact $|C|$",
       "Wr_mag": r"$|w_r\mathcal{G}|$", "W_mag": r"$|\mathcal{G}|$", "legacy_abs": "Legacy $|C|$",
       "random": "Random"}
STY = {"contrastive": ("k", "-", "D"), "exact": ("k", "-", "o"), "exact_abs": ("0.4", "--", "s"),
       "Wr_mag": ("0.55", ":", "+"), "W_mag": ("0.6", "--", "x"), "legacy_abs": ("0.7", "-.", "*"),
       "random": ("0.75", "-", ".")}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, (name, ds) in zip(axes, DS):
    s = load(f"results/dim/{ds}_tucker/summary.json")
    if not s:
        ax.set_title(f"{name} (pending)"); continue
    ks = s["core"]["k"]
    for m, lab in LAB.items():
        d = s["core"]["methods"].get(m)
        if not d:
            continue
        c, ls, mk = STY[m]
        lo = [x[0] for x in d["flip_ci"]]; hi = [x[1] for x in d["flip_ci"]]
        ax.plot(ks, d["flip_rate"], ls=ls, marker=mk, color=c, ms=3, lw=1, label=lab)
        ax.fill_between(ks, lo, hi, color=c, alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_title(name); ax.set_xlabel("core entries zeroed $k$")
axes[0].set_ylabel("flip rate (top-1 lost)")
[a.legend(frameon=False, fontsize=6.5, loc="upper left") for a in axes[:1] if a.get_legend_handles_labels()[0]]
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_deletion.pdf")); plt.close(fig)
print("figures written to", OUT)
