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
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_reliance.pdf")); fig.savefig(os.path.join(OUT, "fig_reliance.png"), dpi=150); plt.close(fig)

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
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_sources.pdf")); fig.savefig(os.path.join(OUT, "fig_sources.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- head invariance
# Reference-free check: share of random other heads for which the unmodified model gives the
# same top answer, for top-1 predictions split by the decomposition's prior-support label.
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)   # one IEEE column
for ax, (name, ds) in zip(axes, DS):
    p_inv = os.path.join(ROOT, f"results/invariance/{ds}_tucker_per_query.npy")
    p_src = os.path.join(ROOT, f"results/sources/{ds}_tucker_refent_raw.npz")   # paper default reference
    if not os.path.exists(p_src):
        p_src = os.path.join(ROOT, f"results/sources/{ds}_tucker_raw.npz")
    if not (os.path.exists(p_inv) and os.path.exists(p_src)):
        ax.set_title(f"{name} (pending)"); continue
    inv, z = np.load(p_inv), np.load(p_src)
    top1 = np.where(z["ranks"] == 1)[0]
    v, ps = inv[top1], (z["agnostic_rank"] == 1)[top1]
    ok = ~np.isnan(v)
    bins = np.linspace(0, 1, 21)
    ax.hist(v[ok & ~ps], bins=bins, color="0.25", alpha=0.9, label=f"head-reliant (n={int((ok & ~ps).sum())})")
    ax.hist(v[ok & ps], bins=bins, color="0.7", alpha=0.9, label=f"prior-supported (n={int((ok & ps).sum())})")
    ax.set_title(name, fontsize=7); ax.tick_params(labelsize=6)
fig.supxlabel("share of other heads given the same answer", fontsize=6.5, y=0.02)
axes[0].set_ylabel("top-1 predictions", fontsize=6.5)
[a.legend(frameon=False, fontsize=5.5, loc="upper center") for a in axes[:1] if a.get_legend_handles_labels()[0]]
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_invariance.pdf")); fig.savefig(os.path.join(OUT, "fig_invariance.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- the isolated prior is a frequency table
# One point per correct top-1 prediction: margin of the answer under the head-independent terms
# alone (y) against its margin under plain training counts (x). Density in one sequential hue.
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)   # one IEEE column
for ax, (name, ds) in zip(axes, [("FB15k-237", "fb15k237"), ("CoDEx-M", "codexm")]):
    p = os.path.join(ROOT, f"results/frequency/{ds}_tucker_per_query.npz")
    q = load(f"results/frequency/{ds}_tucker.json")
    if not (os.path.exists(p) and q):
        ax.set_title(f"{name} (pending)", fontsize=7); continue
    z, top1 = np.load(p), np.load(os.path.join(ROOT, f"results/sources/{ds}_tucker_refent_raw.npz"))["ranks"] == 1
    ax.axhline(0, color="0.8", lw=0.6, zorder=0); ax.axvline(0, color="0.8", lw=0.6, zorder=0)
    h = ax.hexbin(z["freq_margin"][top1], z["prior_margin"][top1], gridsize=(28, 16), bins="log", mincnt=1,
                  cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cfe0f5", "#0b2f66"]), linewidths=0.1)
    rho = q["top1"]["spearman_exact_vs_freq_margin"]
    ax.set_title(f"{name}\nSpearman {rho:.2f}", fontsize=7); ax.tick_params(labelsize=6)
cb = fig.colorbar(h, ax=axes, pad=0.02, aspect=25); cb.set_label("predictions", fontsize=6); cb.ax.tick_params(labelsize=5.5)
axes[0].set_ylabel("margin, head-independent\nterms (logits)", fontsize=6.5)
fig.supxlabel("margin by training counts of $(\\cdot,r,t)$ (log scale)", fontsize=6.5, x=0.45, y=-0.06)
fig.savefig(os.path.join(OUT, "fig_frequency.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "fig_frequency.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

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
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_deletion.pdf")); fig.savefig(os.path.join(OUT, "fig_deletion.png"), dpi=150); plt.close(fig)
print("figures written to", OUT)
