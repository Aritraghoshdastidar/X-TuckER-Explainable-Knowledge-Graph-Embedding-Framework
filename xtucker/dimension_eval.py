"""Rank-based deletion evaluation of dimension-level attributions (Subtask B).

Two unit types are evaluated on predictions the model ranks first (filtered):

* core entries (p, a, b) of the core tensor G (d_r x d_e x d_e);
* head features: the d_e dimensions of the head representation.

Why rank-based? In eval mode the logit is LINEAR in G (and affine in x_h), so zeroing a
set S of core entries lowers the target logit by exactly sum_{S} C. A logit-drop
deletion test is therefore tautological for the exact decomposition. Zeroing entries also
changes every competitor's logit, so whether the prediction *flips* (t loses rank 1) is
not determined by C(t) alone and is a meaningful faithfulness test.

Closed forms used (all verified numerically against autograd in tests and in the
`verify_*` helpers):

* grad x input on the probability w.r.t. G:   G * dP/dG = sigma'(L) * C
* IG on the probability w.r.t. G, zero core:  IG = C * (sigma(L) - sigma(S_bias)) / sum(C)
  (logit at the zero core is S_bias = c1 . e_t).
Both are POSITIVE scalar multiples of C, so they select exactly the same entries as
'exact' -- we still compute them explicitly to show this empirically.

* head features, raw-embedding grad x input on P: sigma'(L) * a0*e_h * g,  g = W_r t~
* head features, IG on e_h with zero-embedding baseline:
  IG = a0*e_h*g * (sigma(L) - sigma(L0)) / S_head,  L0 = S_prior + S_bias.
These are proportional to the *content* attribution a0*e_h*g, which differs from the
exact attribution of the BN0-output feature x_h[a] = a0 e_h + c0 by the BN shift c0.
Which one is 'exact' depends on the intervention: zeroing x_h[a] (intervention 'xh')
vs. zeroing the raw embedding e_h[a] (intervention 'eh', x_h[a] -> c0[a]). We report both.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .decomposition import ExactExplainer

CORE_METHODS = ["exact", "exact_abs", "contrastive", "grad_x_input", "ig",
                "W_mag", "Wr_mag", "legacy_abs", "random"]
HEAD_METHODS = ["exact", "exact_abs", "contrastive", "grad_x_input", "ig", "eh_mag", "random"]


def _sig_prime(x):
    s = torch.sigmoid(x)
    return s * (1 - s)


def _ig_scale(L, L0):
    """(sigma(L) - sigma(L0)) / (L - L0), with the sigma' limit when L ~ L0. Always > 0."""
    d = L - L0
    if abs(float(d)) < 1e-6:
        return _sig_prime(torch.as_tensor(L))
    return (torch.sigmoid(torch.as_tensor(L)) - torch.sigmoid(torch.as_tensor(L0))) / d


class DeletionEvaluator:
    def __init__(self, model, kg, all_true=None, seed=0):
        model.eval()
        self.m, self.kg = model, kg
        self.ex = ExactExplainer(model)
        self.dev = model.E.weight.device
        self.E = model.E.weight.detach()
        self.R = model.R.weight.detach()
        self.G = self.ex.G
        self.d_r, self.d_e = model.d_r, model.d_e
        self.n_units = self.G.numel()
        self.all_true = kg.all_true() if all_true is None else all_true
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self._absW = self.G.abs().flatten()
        self._wr_cache = (None, None)

    # ------------------------------------------------------------------ helpers
    def other_true(self, h, r, t):
        return torch.tensor([x for x in self.all_true[(h, r)] if x != t], dtype=torch.long,
                            device=self.dev)

    @torch.no_grad()
    def base(self, h, r, t):
        """Unmodified quantities for one query."""
        e_h, w_r, e_t = self.E[h], self.R[r], self.E[t]
        x_h = self.ex.a0 * e_h + self.ex.c0
        Wr = torch.einsum("p,pab->ab", w_r, self.G)
        u = x_h @ Wr
        logits = (self.ex.a1 * u + self.ex.c1) @ self.E.t()
        return dict(e_h=e_h, w_r=w_r, e_t=e_t, x_h=x_h, Wr=Wr, u=u, logits=logits)

    def filtered_rank_rows(self, logits_rows, t, filt):
        """logits_rows: (n, n_ent). Filtered rank of t in each row."""
        L = logits_rows.clone()
        if len(filt):
            L[:, filt] = -float("inf")
        tgt = L[:, t]
        return (L > tgt[:, None]).sum(1) + 1

    def foil(self, logits, t, filt):
        L = logits.clone()
        L[t] = -float("inf")
        if len(filt):
            L[filt] = -float("inf")
        return int(torch.argmax(L))

    # ------------------------------------------------------------------ core units
    @torch.no_grad()
    def core_scores(self, method, h, r, t, foil, b):
        """Flat (n_units,) selection score; entries with the highest score are removed first."""
        tt = self.ex.a1 * b["e_t"]
        if method in ("exact", "exact_abs", "grad_x_input", "ig"):
            C = torch.einsum("pab,p,a,b->pab", self.G, b["w_r"], b["x_h"], tt).flatten()
            if method == "exact":
                return C
            if method == "exact_abs":
                return C.abs()
            L = b["logits"][t]
            if method == "grad_x_input":
                return _sig_prime(L) * C
            S_bias = float(self.ex.c1 @ b["e_t"])
            return C * _ig_scale(L, S_bias)
        if method == "contrastive":
            dt = self.ex.a1 * (b["e_t"] - self.E[foil])
            return torch.einsum("pab,p,a,b->pab", self.G, b["w_r"], b["x_h"], dt).flatten()
        if method == "Wr_mag":
            return (b["w_r"][:, None, None] * self.G).abs().flatten()
        if method == "legacy_abs":
            # the legacy notebooks: reshape (no permute) + raw embeddings, no BN; |C| ranking
            Wl = self.G.reshape(self.d_e, self.d_r, self.d_e)
            Cl = torch.einsum("ijk,i,j,k->ijk", Wl, b["e_h"], b["w_r"], b["e_t"])
            return Cl.abs().flatten()      # storage order == G's flat order
        raise ValueError(method)

    @torch.no_grad()
    def core_select(self, method, h, r, t, foil, b, kmax):
        if method == "W_mag":
            if not hasattr(self, "_W_top") or len(self._W_top) < kmax:
                self._W_top = torch.topk(self._absW, kmax).indices
            return self._W_top[:kmax]
        if method == "Wr_mag":
            if self._wr_cache[0] != r or len(self._wr_cache[1]) < kmax:
                self._wr_cache = (r, torch.topk(self.core_scores("Wr_mag", h, r, t, foil, b), kmax).indices)
            return self._wr_cache[1][:kmax]
        if method == "random":
            return torch.randint(0, self.n_units, (kmax,), device=self.dev, generator=self.gen)
        return torch.topk(self.core_scores(method, h, r, t, foil, b), kmax).indices

    @torch.no_grad()
    def core_ablate(self, b, idx, k_grid):
        """Logits (len(k_grid), n_ent) after zeroing the first k selected entries, exactly.

        Removing entry (p,a,b') lowers u[b'] by w_r[p] x_h[a] G[p,a,b'].
        Duplicate indices (only possible for 'random') are removed once.
        """
        de2 = self.d_e * self.d_e
        out = []
        for k in k_grid:
            sel = torch.unique(idx[:k])
            p, rem = sel // de2, sel % de2
            a, bb = rem // self.d_e, rem % self.d_e
            v = b["w_r"][p] * b["x_h"][a] * self.G.flatten()[sel]
            du = torch.zeros(self.d_e, device=self.dev).index_add_(0, bb, v)
            out.append(self.ex.a1 * (b["u"] - du) + self.ex.c1)
        return torch.stack(out) @ self.E.t()

    # ------------------------------------------------------------------ head features
    @torch.no_grad()
    def head_scores(self, method, b, t, foil, intervention):
        g = b["Wr"] @ (self.ex.a1 * b["e_t"])
        content = self.ex.a0 * b["e_h"] * g
        exact_xh = b["x_h"] * g
        ex_vec = exact_xh if intervention == "xh" else content
        L = b["logits"][t]
        if method == "exact":
            return ex_vec
        if method == "exact_abs":
            return ex_vec.abs()
        if method == "contrastive":
            gc = b["Wr"] @ (self.ex.a1 * (b["e_t"] - self.E[foil]))
            base = b["x_h"] if intervention == "xh" else self.ex.a0 * b["e_h"]
            return base * gc
        if method == "grad_x_input":
            return _sig_prime(L) * content
        if method == "ig":
            S_head = float(content.sum())
            return content * _ig_scale(L, L - S_head)
        if method == "eh_mag":
            return b["e_h"].abs()
        if method == "random":
            return torch.rand(self.d_e, device=self.dev, generator=self.gen)
        raise ValueError(method)

    @torch.no_grad()
    def head_ablate(self, b, order, k_grid, intervention):
        rows = []
        for k in k_grid:
            x = b["x_h"].clone()
            sel = order[:k]
            x[sel] = 0.0 if intervention == "xh" else self.ex.c0[sel]
            rows.append(self.ex.a1 * (x @ b["Wr"]) + self.ex.c1)
        return torch.stack(rows) @ self.E.t()

    # ------------------------------------------------------------------ one query
    @torch.no_grad()
    def evaluate_query(self, h, r, t, core_k, head_k, core_methods=CORE_METHODS,
                       head_methods=HEAD_METHODS, interventions=("xh", "eh")):
        b = self.base(h, r, t)
        filt = self.other_true(h, r, t)
        rank0 = int(self.filtered_rank_rows(b["logits"][None], t, filt)[0])
        foil = self.foil(b["logits"], t, filt)
        res = {"h": h, "r": r, "t": t, "foil": foil, "rank0": rank0,
               "p0": float(torch.sigmoid(b["logits"][t])), "core": {}, "head": {}}
        kmax = max(core_k)
        sel_cache = {}
        for m in core_methods:
            idx = self.core_select(m, h, r, t, foil, b, kmax)
            sel_cache[m] = idx
            Lk = self.core_ablate(b, idx, core_k)
            ranks = self.filtered_rank_rows(Lk, t, filt)
            res["core"][m] = {"rank": ranks.tolist(),
                              "p": torch.sigmoid(Lk[:, t]).tolist()}
        # how often do the gradient methods pick exactly the 'exact' set? (should be always)
        if "exact" in sel_cache:
            ref = sel_cache["exact"]
            for m in ("grad_x_input", "ig"):
                if m in sel_cache:
                    res.setdefault("same_set_as_exact", {})[m] = bool(
                        torch.equal(torch.sort(sel_cache[m]).values, torch.sort(ref).values))
        for iv in interventions:
            res["head"][iv] = {}
            for m in head_methods:
                order = torch.argsort(self.head_scores(m, b, t, foil, iv), descending=True)
                Lk = self.head_ablate(b, order, head_k, iv)
                ranks = self.filtered_rank_rows(Lk, t, filt)
                res["head"][iv][m] = {"rank": ranks.tolist(),
                                      "p": torch.sigmoid(Lk[:, t]).tolist()}
        return res


# ---------------------------------------------------------------------- verification
def verify_ig_core(model, h, r, t, steps=64):
    """Riemann (midpoint) IG on P w.r.t. G via autograd vs. the closed form.

    Returns dict(rel_err, completeness_err, cosine)."""
    ev = DeletionEvaluator(model, None, all_true={})
    dev = ev.dev
    G = ev.G
    hb, rb = torch.tensor([h], device=dev), torch.tensor([r], device=dev)
    tot = torch.zeros_like(G)
    for i in range(steps):
        a = (i + 0.5) / steps
        W = (a * G).clone().requires_grad_(True)
        P = torch.sigmoid(model.logits(hb, rb, W)[0, t])
        (gW,) = torch.autograd.grad(P, W)
        tot += gW
    ig = (G * tot / steps).flatten()
    b = ev.base(h, r, t)
    closed = ev.core_scores("ig", h, r, t, None, b)
    L = b["logits"][t]
    S_bias = ev.ex.c1 @ b["e_t"]
    target = torch.sigmoid(L) - torch.sigmoid(S_bias)
    return {"rel_err": float((ig - closed).norm() / closed.norm()),
            "completeness_err": float(abs(ig.sum() - target)),
            "cosine": float(torch.nn.functional.cosine_similarity(ig, closed, dim=0))}


def verify_ig_head(model, h, r, t, steps=64):
    """IG on raw e_h (zero baseline) w.r.t. P via autograd vs. the closed form."""
    ev = DeletionEvaluator(model, None, all_true={})
    b = ev.base(h, r, t)
    e_h = b["e_h"]
    tot = torch.zeros_like(e_h)
    for i in range(steps):
        a = (i + 0.5) / steps
        x = (a * e_h).clone().requires_grad_(True)
        xh = ev.ex.a0 * x + ev.ex.c0
        logit = (ev.ex.a1 * (xh @ b["Wr"]) + ev.ex.c1) @ b["e_t"]
        (g,) = torch.autograd.grad(torch.sigmoid(logit), x)
        tot += g
    ig = e_h * tot / steps
    closed = ev.head_scores("ig", b, t, None, "eh")
    L = b["logits"][t]
    g_ = b["Wr"] @ (ev.ex.a1 * b["e_t"])
    L0 = L - (ev.ex.a0 * e_h * g_).sum()
    return {"rel_err": float((ig - closed).norm() / closed.norm()),
            "completeness_err": float(abs(ig.sum() - (torch.sigmoid(L) - torch.sigmoid(L0))))}


# ---------------------------------------------------------------------- aggregation
def deletion_auc(ranks):
    """Per-query normalised deletion score: mean over the k grid of (1 - 1/rank)."""
    r = np.asarray(ranks, dtype=np.float64)
    return float(np.mean(1.0 - 1.0 / r))


def aggregate(records, unit, methods, k_grid, refs=("contrastive", "exact"), key=None):
    """Flip-rate curves with bootstrap CIs, AUC, and Holm-corrected paired tests."""
    from .stats import bootstrap_ci, holm, mcnemar, wilcoxon

    def get(rec, m):
        return rec[unit][m] if key is None else rec[unit][key][m]

    out = {"k": list(k_grid), "n": len(records), "methods": {}}
    flips, aucs = {}, {}
    for m in methods:
        R = np.array([get(rec, m)["rank"] for rec in records])          # (n, K)
        P = np.array([get(rec, m)["p"] for rec in records])
        F = R > 1
        flips[m] = F
        aucs[m] = np.array([deletion_auc(x) for x in R])
        curve = [bootstrap_ci(F[:, j].astype(float)) for j in range(len(k_grid))]
        out["methods"][m] = {
            "flip_rate": [c[0] for c in curve], "flip_ci": [[c[1], c[2]] for c in curve],
            "mrr_after": [float(np.mean(1 / R[:, j])) for j in range(len(k_grid))],
            "mean_p_after": [float(P[:, j].mean()) for j in range(len(k_grid))],
            "auc": bootstrap_ci(aucs[m]),
        }
    tests = []
    for ref in refs:
        if ref not in methods:
            continue
        for m in methods:
            if m == ref:
                continue
            _, p_auc = wilcoxon(aucs[ref], aucs[m])
            tests.append({"ref": ref, "method": m, "test": "wilcoxon_auc", "k": None,
                          "diff": float(aucs[ref].mean() - aucs[m].mean()), "p": p_auc})
            for j, k in enumerate(k_grid):
                n01, n10, p = mcnemar(flips[ref][:, j], flips[m][:, j])
                tests.append({"ref": ref, "method": m, "test": "mcnemar_flip", "k": k,
                              "ref_only": n10, "method_only": n01, "p": p})
    adj = holm([x["p"] for x in tests]) if tests else []
    for x, a in zip(tests, adj):
        x["p_holm"] = a
    out["tests"] = tests
    return out
