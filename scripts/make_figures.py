"""Paper figures from result files -> paper/generated/*.pdf

fig_reliance.pdf : head reliance of each explained prediction vs. its rank after removing the
                   DAR / Kelpie explanation and retraining (both datasets).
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


# ---------------------------------------------------------------- reliance vs. retraining effect
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
any_data = False
for ax, (name, ds) in zip(axes, DS):
    pred = load(f"results/necessity/{ds}/predictions.json")
    if not pred:
        ax.set_title(f"{name} (pending)"); continue
    hr = np.array([abs(p["S_head"]) / (abs(p["S_head"]) + abs(p["S_prior"]) + abs(p["S_bias"]))
                   for p in pred["predictions"]])
    for meth, mk, col in (("DAR", "o", "k"), ("Kelpie", "^", "0.55")):
        f = [x for x in os.listdir(os.path.join(ROOT, f"results/necessity/{ds}"))
             if x.startswith(f"retrain_{meth}") and x.endswith("_k1.json")]
        if not f:
            continue
        R = np.array(load(f"results/necessity/{ds}/{f[0]}")["ranks"], float)
        jitter = np.random.default_rng(0).uniform(-0.06, 0.06, len(R))
        ax.scatter(hr, np.log10(R) + jitter, s=9, marker=mk, facecolors="none" if mk == "^" else col,
                   edgecolors=col, linewidths=0.7, label=f"{meth} (k=1)")
        any_data = True
    ax.set_title(name); ax.set_xlabel(r"head reliance $\rho$")
    ax.axhline(0, color="0.8", lw=0.6, zorder=0)
axes[0].set_ylabel(r"$\log_{10}$ rank after removal")
if any_data:
    axes[0].legend(frameon=False, loc="upper left")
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
