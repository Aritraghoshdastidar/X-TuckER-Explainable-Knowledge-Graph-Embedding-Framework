"""Rank-based deletion evaluation of dimension-level attributions on a full test set.

Example:
  python scripts/dimension_eval.py --data FB15k-237 --kind tucker \
      --ckpt checkpoints/fb15k237_tucker_s0.pth --out results/dim/fb15k237_tucker
Writes <out>/records.jsonl (resumable), summary.json, curves.csv, deletion.pdf
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtucker.data import load_kg  # noqa: E402
from xtucker.dimension_eval import (CORE_METHODS, HEAD_METHODS, DeletionEvaluator,  # noqa: E402
                                    aggregate, verify_ig_core, verify_ig_head)
from xtucker.lp import filtered_ranks  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402

LABELS = {"exact": "Exact C (ours)", "exact_abs": "Exact |C|", "contrastive": "Contrastive C (ours)",
          "grad_x_input": "Grad×Input", "ig": "Integrated Gradients", "W_mag": "|W| magnitude",
          "Wr_mag": "|w_r·W| magnitude", "legacy_abs": "Legacy (axis-swapped) |C|",
          "random": "Random", "eh_mag": "|e_h| magnitude"}
STYLE = {"exact": ("k", "-", "o"), "exact_abs": ("0.35", "--", "s"), "contrastive": ("k", "-", "D"),
         "grad_x_input": ("0.5", ":", "^"), "ig": ("0.5", "-.", "v"), "W_mag": ("0.6", "--", "x"),
         "Wr_mag": ("0.45", ":", "+"), "legacy_abs": ("0.7", "-.", "*"), "random": ("0.75", "-", "."),
         "eh_mag": ("0.6", "--", "x")}


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("core", None, "core entries zeroed (k)", "Core-tensor entries")]
    for iv, name in (("xh", "BN0-output features zeroed"), ("eh", "raw-embedding features zeroed")):
        if iv in summary.get("head", {}):
            panels.append(("head", iv, "head features zeroed (k)", f"Head features ({name})"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (unit, iv, xl, title) in zip(axes, panels):
        S = summary[unit] if iv is None else summary["head"][iv]
        k = S["k"]
        for m, v in S["methods"].items():
            c, ls, mk = STYLE.get(m, ("0.5", "-", "."))
            fr = np.array(v["flip_rate"]); ci = np.array(v["flip_ci"])
            ax.plot(k, fr, color=c, ls=ls, marker=mk, ms=4, lw=1.3, label=LABELS.get(m, m))
            ax.fill_between(k, ci[:, 0], ci[:, 1], color=c, alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("prediction flip rate")
        ax.set_title(title, fontsize=10); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", default="tucker"); ap.add_argument("--out", required=True)
    ap.add_argument("--max_queries", type=int, default=0, help="0 = all rank-1 test predictions")
    ap.add_argument("--core_k", default="10,100,1000,10000,100000")
    ap.add_argument("--head_k", default="1,2,5,10,20,50")
    ap.add_argument("--n_verify", type=int, default=5, help="IG autograd checks on first n queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    core_k = [int(x) for x in a.core_k.split(",")]
    head_k = [int(x) for x in a.head_k.split(",")]

    kg = load_kg(a.data)
    model = load_checkpoint(a.ckpt, kg, a.kind, device=a.device)
    all_true = kg.all_true()
    t0 = time.time()
    ranks = filtered_ranks(model, kg, kg.test, all_true=all_true)
    top1 = kg.test[ranks == 1]
    rng = np.random.default_rng(a.seed)
    top1 = top1[rng.permutation(len(top1))]
    if a.max_queries:
        top1 = top1[: a.max_queries]
    top1 = top1[np.argsort(top1[:, 1], kind="stable")]      # group by relation (cache)
    print(f"{len(kg.test)} test queries, {int((ranks == 1).sum())} ranked first; evaluating {len(top1)}",
          flush=True)

    ev = DeletionEvaluator(model, kg, all_true=all_true, seed=a.seed)
    core_k = [k for k in core_k if k <= ev.n_units]
    head_k = [k for k in head_k if k <= model.d_e]
    rec_path = os.path.join(a.out, "records.jsonl")
    done = set()
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            for line in f:
                r = json.loads(line); done.add((r["h"], r["r"], r["t"]))
    with open(rec_path, "a") as f:
        for i, (h, r, t) in enumerate(top1.tolist()):
            if (h, r, t) in done:
                continue
            rec = ev.evaluate_query(h, r, t, core_k, head_k)
            f.write(json.dumps(rec) + "\n")
            if (i + 1) % 200 == 0:
                f.flush()
                el = time.time() - t0
                print(f"  {i+1}/{len(top1)}  {el:.0f}s  (~{el/(i+1)*len(top1)/60:.1f} min total)", flush=True)
    records = [json.loads(x) for x in open(rec_path)]
    keyset = {(int(h), int(r), int(t)) for h, r, t in top1.tolist()}
    records = [x for x in records if (x["h"], x["r"], x["t"]) in keyset]

    verify = []
    for (h, r, t) in top1[: a.n_verify].tolist():
        verify.append({"triple": [h, r, t], "ig_core": verify_ig_core(model, h, r, t, steps=64),
                       "ig_head": verify_ig_head(model, h, r, t, steps=64)})

    cm = list(records[0]["core"]); hm = list(records[0]["head"]["xh"])
    same = {m: float(np.mean([x["same_set_as_exact"][m] for x in records]))
            for m in records[0].get("same_set_as_exact", {})}
    summary = {
        "data": a.data, "kind": a.kind, "ckpt": a.ckpt, "n_test": int(len(kg.test)),
        "n_rank1": int((ranks == 1).sum()), "n_evaluated": len(records),
        "n_core_units": ev.n_units, "core_k_fraction": [k / ev.n_units for k in core_k],
        "core": aggregate(records, "core", cm, core_k),
        "head": {iv: aggregate(records, "head", hm, head_k, key=iv) for iv in records[0]["head"]},
        "grad_methods_select_same_entries_as_exact": same,
        "ig_verification": verify, "runtime_s": time.time() - t0,
    }
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "intervention", "method", "k", "flip_rate", "ci_lo", "ci_hi", "mrr_after",
                    "mean_p_after", "auc", "auc_lo", "auc_hi"])
        for unit, iv, S in [("core", "", summary["core"])] + \
                [("head", iv, summary["head"][iv]) for iv in summary["head"]]:
            for m, v in S["methods"].items():
                for j, k in enumerate(S["k"]):
                    w.writerow([unit, iv, m, k, v["flip_rate"][j], *v["flip_ci"][j], v["mrr_after"][j],
                                v["mean_p_after"][j], *v["auc"]])
    plot(summary, os.path.join(a.out, "deletion.pdf"))
    print(json.dumps({u: {m: [round(x, 3) for x in v["flip_rate"]] for m, v in S["methods"].items()}
                      for u, S in [("core", summary["core"])] +
                      [("head_" + iv, summary["head"][iv]) for iv in summary["head"]]}, indent=1))
    print("same-set-as-exact:", same, " IG verification:", verify[:2])
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
