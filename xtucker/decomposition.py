"""Exact, complete decomposition of the *deployed* (eval-mode) Tucker-family logit.

In eval mode dropout is the identity and BatchNorm uses frozen running statistics, so
each BatchNorm layer is an affine map  BN(x) = a * x + c  with
    a = gamma / sqrt(running_var + eps),   c = beta - a * running_mean.

Writing  x_h = a0*e_h + c0  (BN0 output)  and  t~ = a1*e_t,  the logit of model.logits()
for the triple (h, r, t) is EXACTLY

    logit(h,r,t) =  sum_{p,a,b} G[p,a,b] w_r[p] (a0*e_h)[a] t~[b]      (S_head : head-specific evidence)
                 +  sum_{p,a,b} G[p,a,b] w_r[p]  c0[a]      t~[b]      (S_prior: relation->tail prior, head-independent)
                 +  sum_b c1[b] e_t[b]                                  (S_bias : tail popularity, query-independent)

and the per-entry attribution  C[p,a,b] = G[p,a,b] w_r[p] x_h[a] t~[b]  satisfies
sum(C) + S_bias = logit with zero approximation error (up to float rounding).

Index convention: p = relation mode, a = head mode, b = tail mode -- the storage order of
the official TuckER core. (The legacy notebooks reshaped W to (d_e, d_r, d_e), which for
d_e = d_r is a no-op and silently swapped the head and relation modes.)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def bn_affine(bn: nn.Module, d: int, device):
    """(scale, shift) of an eval-mode BatchNorm1d; identity for nn.Identity."""
    if isinstance(bn, nn.BatchNorm1d):
        a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        c = bn.bias - a * bn.running_mean
        return a.detach(), c.detach()
    return torch.ones(d, device=device), torch.zeros(d, device=device)


@dataclass
class Decomposition:
    C: torch.Tensor          # (d_r, d_e, d_e) full attribution tensor, sum = S_head + S_prior
    S_head: float
    S_prior: float
    S_bias: float
    logit: float             # S_head + S_prior + S_bias
    A_rel: torch.Tensor      # (d_r,)  sum over a, b
    A_head: torch.Tensor     # (d_e,)  sum over p, b
    A_tail: torch.Tensor     # (d_e,)  sum over p, a

    @property
    def prob(self):
        return float(torch.sigmoid(torch.tensor(self.logit)))


class ExactExplainer:
    """Precomputes the affine BN parameters once; then explains any triple exactly."""

    def __init__(self, model, reference: str = "zero"):
        """reference: head embedding that defines 'no head-specific evidence'.
        'zero'        -- e_h = 0 (BN0 output c0);
        'bn_mean'     -- BN0 running mean (the average head seen in training; BN0 output = beta0);
        'entity_mean' -- mean entity embedding (for models without BN).
        Every choice gives an exact split; only the head/prior boundary moves."""
        model.eval()
        self.m = model
        dev = model.E.weight.device
        self.dev = dev
        self.a0, self.c0 = bn_affine(model.bn0, model.d_e, dev)
        self.a1, self.c1 = bn_affine(model.bn1, model.d_e, dev)
        self.G = model.W.detach()                      # (d_r, d_e, d_e)
        if reference == "zero":
            self.ref = torch.zeros(model.d_e, device=dev)
        elif reference == "bn_mean" and isinstance(model.bn0, nn.BatchNorm1d):
            self.ref = model.bn0.running_mean.detach().clone()
        elif reference in ("entity_mean", "bn_mean"):
            self.ref = model.E.weight.detach().mean(0)
        else:
            raise ValueError(reference)
        self.reference = reference
        # x_h = a0*e_h + c0 = a0*(e_h - ref) + p0,  p0 = a0*ref + c0 (head-independent part)
        self.p0 = self.a0 * self.ref + self.c0

    # ---------- building blocks ----------
    def parts(self, h, r, t):
        E, R = self.m.E.weight.detach(), self.m.R.weight.detach()
        e_h, w_r, e_t = E[h], R[r], E[t]
        return e_h, w_r, e_t

    @torch.no_grad()
    def tensor(self, h: int, r: int, t: int, split: bool = False):
        e_h, w_r, e_t = self.parts(h, r, t)
        tt = self.a1 * e_t
        if split:
            Ch = torch.einsum("pab,p,a,b->pab", self.G, w_r, self.a0 * (e_h - self.ref), tt)
            Cp = torch.einsum("pab,p,a,b->pab", self.G, w_r, self.p0, tt)
            return Ch, Cp
        return torch.einsum("pab,p,a,b->pab", self.G, w_r, self.a0 * e_h + self.c0, tt)

    @torch.no_grad()
    def explain(self, h: int, r: int, t: int) -> Decomposition:
        e_h, w_r, e_t = self.parts(h, r, t)
        Ch, Cp = self.tensor(h, r, t, split=True)
        C = Ch + Cp
        S_bias = float(self.c1 @ e_t)
        S_head, S_prior = float(Ch.sum()), float(Cp.sum())
        return Decomposition(C, S_head, S_prior, S_bias, S_head + S_prior + S_bias,
                             C.sum((1, 2)), C.sum((0, 2)), C.sum((0, 1)))

    # ---------- cheap vectorised quantities (no 8M-entry tensor) ----------
    @torch.no_grad()
    def sources(self, h, r, t):
        """Batched three-way split (S_head, S_prior, S_bias) for index tensors h, r, t."""
        t = torch.as_tensor(t, device=self.dev)
        return self.sources_for_tail_vectors(h, r, self.m.E.weight[t])

    def sources_for_tail_vectors(self, h, r, et):
        """(S_head, S_prior, S_bias) with arbitrary tail vectors et (n, d_e) or (d_e,).

        Every source is linear in the tail embedding, so passing e_t - mean(E) gives sources
        centred over all candidate tails (per-query constants removed, ranking unchanged).
        """
        E, R = self.m.E.weight, self.m.R.weight
        h, r = (torch.as_tensor(x, device=self.dev) for x in (h, r))
        et = torch.as_tensor(et, device=self.dev, dtype=E.dtype)
        if et.dim() == 1:
            et = et.expand(len(h), -1)
        Wr = torch.einsum("np,pab->nab", R[r], self.G)              # (n, d_e, d_e)
        tt = self.a1 * et
        S_head = torch.einsum("na,nab,nb->n", self.a0 * (E[h] - self.ref), Wr, tt)
        S_prior = torch.einsum("a,nab,nb->n", self.p0, Wr, tt)
        S_bias = et @ self.c1
        return S_head, S_prior, S_bias

    @torch.no_grad()
    def head_dim_attribution(self, h, r, t):
        """Exact per-head-dimension contribution of e_h (content part only), batched.

        alpha[n, a] = (a0*(e_h - ref))[a] * g[a],  g = W_r t~ ;  sum_a alpha = S_head.
        """
        E, R = self.m.E.weight, self.m.R.weight
        h, r, t = (torch.as_tensor(x, device=self.dev) for x in (h, r, t))
        Wr = torch.einsum("np,pab->nab", R[r], self.G)
        g = torch.einsum("nab,nb->na", Wr, self.a1 * E[t])
        return (self.a0 * (E[h] - self.ref)) * g

    @torch.no_grad()
    def contrastive(self, h: int, r: int, t: int, t_foil: int) -> Decomposition:
        """Exact 'why t rather than t_foil?' decomposition: C_t - C_foil sums to the logit gap."""
        d1, d2 = self.explain(h, r, t), self.explain(h, r, t_foil)
        C = d1.C - d2.C
        return Decomposition(C, d1.S_head - d2.S_head, d1.S_prior - d2.S_prior,
                             d1.S_bias - d2.S_bias, d1.logit - d2.logit,
                             C.sum((1, 2)), C.sum((0, 2)), C.sum((0, 1)))


@torch.no_grad()
def model_logit(model, h: int, r: int, t: int, W=None) -> float:
    model.eval()
    dev = model.E.weight.device
    out = model.logits(torch.tensor([h], device=dev), torch.tensor([r], device=dev), W)
    return float(out[0, t])
