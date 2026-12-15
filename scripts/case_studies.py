"""End-user explanation cards (human-centred presentation of the exact decomposition).

A card answers, in plain language and with exact numbers:
  1. What is predicted, how confidently?
  2. How much of the ranking-relevant evidence is about THIS head entity vs. a general
     relation->tail prior vs. a per-tail offset (sources centred over all candidate tails, so
     constants that cannot change the ranking are removed)? Would the model predict the same
     tail for ANY head?
     How often is it the answer of the relation in the training data?
  3. Why this tail rather than the runner-up? (exact contrastive split of the logit gap)
  4. Which training facts about the head support it? (DAR, top-3)
  5. Which latent relation factors carry the head-specific evidence, labelled by the
     relations that load most on them.

  python scripts/case_studies.py --data FB15k-237 --ckpt checkpoints/fb15k237_tucker_s0.pth \
      --out results/case_studies/fb15k237.md --n 6
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtucker.data import DATA_ROOT, load_kg  # noqa: E402
from xtucker.decomposition import ExactExplainer  # noqa: E402
from xtucker.facts import DAR, FactIndex  # noqa: E402
from xtucker.lp import filtered_ranks  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402


def load_names(kg):
    p = os.path.join(DATA_ROOT, kg.name, "entity2text.txt")
    names = {}
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            k, _, v = line.rstrip("\n").partition("\t")
            names[k] = v.split(",")[0].strip()
    return lambda e: names.get(e, e)


def rel_name(r):
    inv = r.endswith("_reverse")
    r = r[:-8] if inv else r
    parts = [p for p in re.split(r"[./]", r) if p]
    last = parts[-1].replace("_", " ").strip()
    if len(parts) > 2 and parts[-1] in ("film", "location", "person", "group", "type"):
        last = parts[-2].replace("_", " ") + " " + last
    return ("inverse of " if inv else "") + last


def factor_labels(m, kg, top=3):
    """Label each relation-mode factor p by the relations with the largest positive loading."""
    R = m.R.weight.detach().cpu().numpy()
    Rn = R / (np.abs(R).max(0, keepdims=True) + 1e-12)
    return [", ".join(rel_name(kg.relations[i]) for i in np.argsort(-Rn[:, p])[:top])
            for p in range(R.shape[1])]


def pct(x, tot):
    return f"{100 * abs(x) / tot:.0f}%"


def card(m, kg, ex, dar, idx, h, r, t, name, labels, all_true):
    dev = m.E.weight.device
    with torch.no_grad():
        L = m.logits(torch.tensor([h], device=dev), torch.tensor([r], device=dev))[0]
    filt = [x for x in all_true[(h, r)] if x != t]
    Lf = L.clone(); Lf[filt] = -float("inf"); Lf[t] = -float("inf")
    foil = int(torch.argmax(Lf))
    d = ex.explain(h, r, t)
    c = ex.contrastive(h, r, t, foil)
    E = m.E.weight
    with torch.no_grad():
        cen = [float(x[0]) for x in ex.sources_for_tail_vectors([h], [r], (E[t] - E.mean(0))[None])]
    tot = sum(abs(x) for x in cen)
    # head-agnostic check: rank of t using only the head-independent terms
    Wr = torch.einsum("p,pab->ab", m.R.weight[r], ex.G)
    L0 = (ex.p0 @ Wr * ex.a1) @ m.E.weight.t() + m.E.weight @ ex.c1
    L0[filt] = -float("inf")
    agn_rank = int((L0 >= L0[t]).sum())   # ties count against t (pessimistic)
    # counting baseline: how often is each tail the answer of r in training (reciprocals included)?
    cnt = np.bincount(kg.train[kg.train[:, 1] == r, 2], minlength=len(kg.entities)).astype(float)
    cnt[filt] = -1
    cnt_rank = int((cnt >= cnt[t]).sum())
    H, T, F, Rn = name(kg.entities[h]), name(kg.entities[t]), name(kg.entities[foil]), rel_name(kg.relations[r])
    lines = [f"### ({H}, {Rn}, ?)  →  **{T}**",
             f"- **Prediction:** {T} is ranked 1st with probability {d.prob:.2f} "
             f"(logit {d.logit:+.2f} = head-specific {d.S_head:+.2f} + relation→tail prior "
             f"{d.S_prior:+.2f} + offset for {T} {d.S_bias:+.2f}; exact).",
             f"- **Would the model answer the same without {H}?** Of the evidence that distinguishes {T} from other candidates, "
             f"{pct(cen[0], tot)} is specific to {H}, {pct(cen[1], tot)} is a general '{Rn} → {T}' pattern "
             f"and {pct(cen[2], tot)} is a fixed preference for {T}. " + (f"Without any information about {H} the model would *still* rank {T} first "
                                       f"— it would give this answer for an average entity."
                                       if agn_rank == 1 else
                                       f"Without the head-specific part {T} would drop to rank {agn_rank}."),
             f"- **How common is this answer?** '{Rn} → {T}' holds for {int(cnt[t])} training facts. By this count "
             f"alone, {T} would be ranked {cnt_rank}.",
             f"- **Why {T} rather than {F}?** The gap of {c.logit:+.2f} logits splits into "
             f"{c.S_head:+.2f} head-specific, {c.S_prior:+.2f} prior and {c.S_bias:+.2f} offset."]
    if agn_rank > 1:
        rows = dar.explain(h, r, t, 3)
        sc = dar.scores(h, r, t, np.array(rows)) if rows else []
        facts = "; ".join(f"({H}, {rel_name(kg.relations[kg.train[x,1]])}, {name(kg.entities[kg.train[x,2]])})"
                          for x in rows)
        lines.append(f"- **Supporting facts about {H} (DAR):** {facts}.")
    else:
        lines.append(f"- **Supporting facts:** not shown — the model does not need anything that is "
                     f"known about {H} for this answer, so listing its facts could suggest a reason it does not need.")
    A = d.A_rel.cpu().numpy()
    Ah = ex.tensor(h, r, t, split=True)[0].sum((1, 2)).cpu().numpy()   # head-specific per factor
    top = np.argsort(-np.abs(Ah))[:3]
    lines.append("- **Latent factors carrying the head-specific evidence:** " + "; ".join(
        f"factor {p} [{labels[p]}] {Ah[p]:+.2f}" for p in top) + ".")
    return "\n".join(lines) + "\n", {"agnostic": agn_rank == 1}


ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kind", default="tucker"); ap.add_argument("--ckpt")
ap.add_argument("--out"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()
kg = load_kg(a.data)
m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
ex = ExactExplainer(m, reference="entity_mean")   # paper default reference
idx = FactIndex(kg)
dar = DAR(m, kg, idx, ex=ex, variant="cos")
name = load_names(kg)
labels = factor_labels(m, kg)
all_true = kg.all_true()
ranks = filtered_ranks(m, kg, kg.test, all_true=all_true)
cand = np.where(ranks == 1)[0]
Tc = torch.as_tensor(kg.test[cand].T, device="cuda")
with torch.no_grad():
    Ew = m.E.weight
    sh, sp, sb = (x.cpu().numpy() for x in ex.sources_for_tail_vectors(Tc[0], Tc[1], Ew[Tc[2]] - Ew.mean(0)))
hr = np.abs(sh) / (np.abs(sh) + np.abs(sp) + np.abs(sb))
rng = np.random.default_rng(a.seed)
hi = cand[hr > np.quantile(hr, 0.8)]; lo = cand[hr < np.quantile(hr, 0.2)]
pick = list(rng.choice(hi, a.n // 2, replace=False)) + list(rng.choice(lo, a.n - a.n // 2, replace=False))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    f.write(f"# Explanation cards — {a.data} / {a.kind}\n\nFirst {a.n//2}: high head reliance; "
            f"last {a.n - a.n//2}: low head reliance (prediction driven by the relation prior).\n\n")
    for i in pick:
        h, r, t = (int(x) for x in kg.test[i])
        txt, _ = card(m, kg, ex, dar, idx, h, r, t, name, labels, all_true)
        f.write(txt + "\n")
print("wrote", a.out)
