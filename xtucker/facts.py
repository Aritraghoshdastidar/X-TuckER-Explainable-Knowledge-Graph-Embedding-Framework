"""Fact-level (training-triple) explanations for Tucker-family link predictions.

Setting (Kelpie's native "necessary explanation" setting, Rossi et al., SIGMOD 2022):
explain a prediction (h, r, t) by a small set X of training facts featuring the head h,
such that removing X from the training graph and retraining makes the model no longer
predict t.

Every training fact is stored twice in kg.train (the fact and its reciprocal). We always
treat the two rows as ONE fact: candidates are the rows with row[0] == h (one row per fact),
and removal drops both rows (`FactIndex.remove`).

Explainers (all return candidate *row indices* into kg.train, most relevant first):

* DAR  (ours) -- decomposition-aligned relevance. By the exact eval-mode decomposition
  (xtucker.decomposition) the only part of logit(h,r,t) that depends on h is
  S_head = sum_a alpha_q[a],  alpha_q = (a0*e_h) * g_q,  g_q = W_r (a1*e_t).
  Each training fact f = (h, r', x) has its own exact head-dimension attribution
  alpha_f = (a0*e_h) * g_f. A fact is relevant when it is explained by the *same*
  latent head dimensions, with the same signs, as the query.
      'dot'             <alpha_q, alpha_f>
      'cos'             <alpha_q, alpha_f> / (|alpha_q| |alpha_f|)
      'tracin_weighted' (1 - sigma(s_f)) <alpha_q, alpha_f>
* TracIn -- last-checkpoint TracIn restricted to e_h:
      (1 - sigma(s_f)) <grad_{e_h} s_q, grad_{e_h} s_f>,  grad_{e_h} s = a0 * g.
* CRIAGE -- first-order influence (Pezeshkpour et al., NAACL 2019), adapted to the head
  embedding (the original targets the object embedding). In eval mode s is *linear* in e_h:
  s_f = z_f . e_h + const with z_f = a0 * g_f, so the BCE Hessian over the positive facts of h
  is exactly  H = sum_f sigma_f (1 - sigma_f) z_f z_f^T  (+ ridge).
  Removing f moves the optimum by  delta e_h = H^{-1} grad l_f = -(1 - sigma_f) H^{-1} z_f
  (l_f = -log sigma(s_f), grad l_f = -(1 - sigma_f) z_f), hence
      delta s_q = z_q^T delta e_h = -(1 - sigma_f) z_q^T H^{-1} z_f.
  Relevance (necessity) = -delta s_q. As in CRIAGE, only positive facts enter H (the 1-N
  negatives are ignored). Ridge: lambda = 1e-3 * trace(H)/d + 1e-8.
* Kelpie -- faithful re-implementation (the original code has no TuckER support):
  (i) topology pre-filter: the 20 candidate facts (h, r', x) whose x is closest to t in the
  undirected training graph (BFS; ties broken by a seeded random permutation);
  (ii) relevance by post-training: a "mimic" of h -- a fresh embedding trained on h's facts
  with all other parameters frozen and BN in eval mode, same 1-N BCE + label-smoothing loss --
  is trained with and without the candidate fact(s); relevance = filtered rank of t without
  minus rank with (ties broken by the logit drop);
  (iii) builder: best single fact for k = 1; greedy extension (add the fact maximising the
  combination's relevance, re-post-training each combination) for k > 1.
* Random -- k random candidate facts (seeded by the query).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
import torch.nn.functional as F

from .decomposition import ExactExplainer


# ─────────────────────────────────────────────────────────────────────────────
#  Fact bookkeeping (reciprocal pairs)
# ─────────────────────────────────────────────────────────────────────────────
class FactIndex:
    def __init__(self, kg, train=None):
        self.kg = kg
        self.train = kg.train if train is None else train
        tr = self.train
        key = {(int(h), int(r), int(t)): i for i, (h, r, t) in enumerate(tr)}
        inv = np.array([kg.inverse_relation(r) for r in range(kg.n_rel)], dtype=np.int64)
        self.inv_rel = inv
        self.pair = np.array([key[(int(t), int(inv[r]), int(h))] for h, r, t in tr], dtype=np.int64)
        self.fact_id = np.minimum(np.arange(len(tr)), self.pair)
        order = np.argsort(tr[:, 0], kind="stable")
        heads = tr[order, 0]
        bounds = np.searchsorted(heads, np.arange(kg.n_ent + 1))
        self._order, self._bounds = order, bounds

    def head_rows(self, h):
        return self._order[self._bounds[h]:self._bounds[h + 1]]

    def candidates(self, h):
        """One row per training fact featuring h, in the orientation (h, r', x)."""
        rows = self.head_rows(h)
        _, first = np.unique(self.fact_id[rows], return_index=True)
        return np.sort(rows[first])

    def expand(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        return np.unique(np.concatenate([rows, self.pair[rows]])) if len(rows) else rows

    def remove(self, rows):
        """Training array with the given facts (both directions) removed."""
        drop = np.zeros(len(self.train), bool)
        drop[self.expand(rows)] = True
        return self.train[~drop]

    def triple(self, row):
        h, r, t = self.train[row]
        return (self.kg.entities[h], self.kg.relations[r], self.kg.entities[t])


def head_reliance(ex: ExactExplainer, h, r, t):
    sh, sp_, sb = ex.sources([h], [r], [t])
    sh, sp_, sb = float(sh[0]), float(sp_[0]), float(sb[0])
    return sh / (abs(sh) + abs(sp_) + abs(sb) + 1e-12)


# ─────────────────────────────────────────────────────────────────────────────
#  Shared vectorised quantities
# ─────────────────────────────────────────────────────────────────────────────
class _Base:
    name = "base"

    def __init__(self, model, kg, index: FactIndex, ex: ExactExplainer | None = None):
        self.m, self.kg, self.idx = model, kg, index
        self.ex = ex if ex is not None else ExactExplainer(model)
        self.dev = model.E.weight.device

    @torch.no_grad()
    def g(self, rs, ts, chunk=256):
        """g[n] = W_{r_n} (a1 * e_{t_n}) in R^{d_e}  (so grad_{e_h} s = a0 * g)."""
        ex = self.ex
        E, R = self.m.E.weight, self.m.R.weight
        rs = torch.as_tensor(np.asarray(rs), device=self.dev)
        ts = torch.as_tensor(np.asarray(ts), device=self.dev)
        out = []
        for s in range(0, len(rs), chunk):
            Wr = (R[rs[s:s + chunk]] @ ex.G.view(ex.G.shape[0], -1)).view(-1, self.m.d_e, self.m.d_e)
            out.append(torch.einsum("nab,nb->na", Wr, ex.a1 * E[ts[s:s + chunk]]))
        return torch.cat(out) if out else torch.zeros(0, self.m.d_e, device=self.dev)

    @torch.no_grad()
    def logit_from_g(self, h, g, ts):
        ex, E = self.ex, self.m.E.weight
        x_h = ex.a0 * E[h] + ex.c0
        ts = torch.as_tensor(np.asarray(ts), device=self.dev)
        return g @ x_h + E[ts] @ ex.c1

    def scores(self, h, r, t, cand):
        raise NotImplementedError

    def explain(self, h, r, t, k):
        cand = self.idx.candidates(h)
        if len(cand) == 0:
            return []
        s = self.scores(h, r, t, cand)
        order = np.argsort(-np.asarray(s), kind="stable")
        return [int(x) for x in cand[order[:k]]]


class DAR(_Base):
    def __init__(self, *a, variant="dot", **kw):
        super().__init__(*a, **kw)
        self.variant = variant
        self.name = f"DAR-{variant}"

    @torch.no_grad()
    def scores(self, h, r, t, cand):
        ex, E = self.ex, self.m.E.weight
        tr = self.idx.train
        gq = self.g([r], [t])[0]
        gf = self.g(tr[cand, 1], tr[cand, 2])
        xh = ex.a0 * E[h]
        aq, af = xh * gq, xh * gf
        dot = af @ aq
        if self.variant == "dot":
            s = dot
        elif self.variant == "cos":
            s = dot / (af.norm(dim=1) * aq.norm() + 1e-12)
        elif self.variant == "tracin_weighted":
            sf = self.logit_from_g(h, gf, tr[cand, 2])
            s = (1 - torch.sigmoid(sf)) * dot
        else:
            raise ValueError(self.variant)
        return s.cpu().numpy()


class TracIn(_Base):
    name = "TracIn"

    @torch.no_grad()
    def scores(self, h, r, t, cand):
        ex, tr = self.ex, self.idx.train
        gq = self.g([r], [t])[0]
        gf = self.g(tr[cand, 1], tr[cand, 2])
        sf = self.logit_from_g(h, gf, tr[cand, 2])
        zq, zf = ex.a0 * gq, ex.a0 * gf
        return ((1 - torch.sigmoid(sf)) * (zf @ zq)).cpu().numpy()


class GradCos(_Base):
    """Gradient-similarity instance attribution (Bhardwaj et al., EMNLP 2021), head-restricted:
    cos(grad_{e_h} s_q, grad_{e_h} s_f)."""
    name = "GradCos"

    @torch.no_grad()
    def scores(self, h, r, t, cand):
        ex, tr = self.ex, self.idx.train
        zq = ex.a0 * self.g([r], [t])[0]
        zf = ex.a0 * self.g(tr[cand, 1], tr[cand, 2])
        return (zf @ zq / (zf.norm(dim=1) * zq.norm() + 1e-12)).cpu().numpy()


class CRIAGE(_Base):
    name = "CRIAGE"
    ridge = 1e-3

    @torch.no_grad()
    def scores(self, h, r, t, cand):
        ex, tr = self.ex, self.idx.train
        # Hessian over ALL positive facts of h (both orientations collapse to the h-headed row)
        gq = self.g([r], [t])[0]
        gf = self.g(tr[cand, 1], tr[cand, 2])
        sf = self.logit_from_g(h, gf, tr[cand, 2])
        sig = torch.sigmoid(sf).double()
        zq, zf = (ex.a0 * gq).double(), (ex.a0 * gf).double()
        H = zf.t() @ (zf * (sig * (1 - sig))[:, None])
        d = H.shape[0]
        lam = self.ridge * float(torch.trace(H)) / d + 1e-8
        H = H + lam * torch.eye(d, device=H.device, dtype=H.dtype)
        v = torch.linalg.solve(H, zq)                     # H^{-1} z_q
        delta_sq = -(1 - sig) * (zf @ v)                   # change of s_q if f is removed
        return (-delta_sq).float().cpu().numpy()          # relevance = predicted drop


class RandomExplainer(_Base):
    name = "Random"

    def __init__(self, *a, seed=0, **kw):
        super().__init__(*a, **kw)
        self.seed = seed

    def scores(self, h, r, t, cand):
        rng = np.random.default_rng(hash((self.seed, int(h), int(r), int(t))) % (2 ** 32))
        return rng.random(len(cand))


# ─────────────────────────────────────────────────────────────────────────────
#  Post-training of mimic entities (Kelpie engine; also used by the proxy evaluation)
# ─────────────────────────────────────────────────────────────────────────────
class MimicTrainer:
    """Learn fresh head embeddings ("mimics") from given fact sets with everything else frozen.

    All mimics of one call share the same random initialisation, so differences between them
    are caused only by their training facts.
    """

    def __init__(self, model, kg, index: FactIndex, ex: ExactExplainer | None = None,
                 steps=300, lr=0.01, ls=0.1, max_logits=24_000_000, all_true=None):
        self.m, self.kg, self.idx = model, kg, index
        self.ex = ex if ex is not None else ExactExplainer(model)
        self.steps, self.lr, self.ls = steps, lr, ls
        self.max_logits = max_logits
        self.dev = model.E.weight.device
        self.all_true = kg.all_true() if all_true is None else all_true
        self.std = float(model.E.weight.detach().std())

    def train_and_rank(self, h, r, t, fact_sets, seed=0):
        """fact_sets: list of arrays of h-headed train rows. Returns (ranks, logits_t)."""
        m, ex, tr = self.m, self.ex, self.idx.train
        E = self.m.E.weight.detach()
        R = self.m.R.weight.detach()
        n_ent, d = self.kg.n_ent, self.m.d_e
        # relation set U = relations of all facts (union) + the query relation
        rels = np.unique(np.concatenate([tr[np.asarray(fs, dtype=np.int64), 1] for fs in fact_sets] + [[r]]))
        u_of = {int(x): i for i, x in enumerate(rels)}
        U = len(rels)
        with torch.no_grad():
            WrU = (R[torch.as_tensor(rels, device=self.dev)] @ ex.G.view(ex.G.shape[0], -1)).view(U, d, d)
        g = torch.Generator(device="cpu").manual_seed(int(seed) * 1_000_003 + int(h))
        init = (torch.randn(d, generator=g) * self.std).to(self.dev)
        ranks, logits_t = [], []
        per = max(1, self.max_logits // (U * n_ent))
        filt = [x for x in self.all_true[(int(h), int(r))] if x != t]
        q_u = u_of[int(r)]
        for s in range(0, len(fact_sets), per):
            chunk = fact_sets[s:s + per]
            M = len(chunk)
            tgt = torch.zeros(M, U, n_ent, device=self.dev)
            valid = torch.zeros(M, U, dtype=torch.bool, device=self.dev)
            for i, fs in enumerate(chunk):
                fs = np.asarray(fs, dtype=np.int64)
                if len(fs) == 0:
                    continue
                ui = torch.as_tensor([u_of[int(x)] for x in tr[fs, 1]], device=self.dev)
                ti = torch.as_tensor(tr[fs, 2], device=self.dev)
                tgt[i, ui, ti] = 1.0
                valid[i, ui] = True
            tgt = (1 - self.ls) * tgt + 1.0 / n_ent
            P = init.repeat(M, 1).clone().requires_grad_(True)
            opt = torch.optim.Adam([P], lr=self.lr)
            vmask = valid.float()
            denom = vmask.sum().clamp_min(1) * n_ent
            for _ in range(self.steps):
                opt.zero_grad(set_to_none=True)
                x = ex.a0 * P + ex.c0                                   # (M, d)
                u = torch.einsum("ma,uab->mub", x, WrU)                 # (M, U, d)
                lg = (ex.a1 * u + ex.c1) @ E.t()                        # (M, U, n_ent)
                l = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none").sum(-1)
                loss = (l * vmask).sum() / denom
                loss.backward()
                opt.step()
            with torch.no_grad():
                x = ex.a0 * P + ex.c0
                u = x @ WrU[q_u]                                        # (M, d)
                lg = (ex.a1 * u + ex.c1) @ E.t()                        # (M, n_ent)
                lt = lg[:, t].clone()
                if filt:
                    lg[:, filt] = -float("inf")
                rk = (lg > lt[:, None]).sum(1) + 1
            ranks.extend(rk.tolist()); logits_t.extend(lt.tolist())
            del tgt, P, opt
        return np.array(ranks), np.array(logits_t)


class Kelpie(_Base):
    name = "Kelpie"

    def __init__(self, model, kg, index, ex=None, prefilter=20, steps=300, lr=0.01, seed=0,
                 all_true=None, trainer=None):
        super().__init__(model, kg, index, ex)
        self.prefilter, self.seed = prefilter, seed
        self.trainer = trainer or MimicTrainer(model, kg, index, self.ex, steps=steps, lr=lr,
                                               all_true=all_true)
        tr = index.train
        n = kg.n_ent
        A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(n, n)).tocsr()
        self.A = ((A + A.T) > 0).astype(np.float32).tocsr()

    def promising(self, h, t, cand):
        dist = shortest_path(self.A, method="D", unweighted=True, directed=False, indices=int(t))
        x = self.idx.train[cand, 2]
        dx = dist[x]
        rng = np.random.default_rng(self.seed * 7919 + int(h) * 31 + int(t))
        tie = rng.random(len(cand))
        order = np.lexsort((tie, dx))
        return cand[order[: self.prefilter]]

    def _relevance(self, h, r, t, cand, removals):
        allf = cand
        sets = [allf] + [np.setdiff1d(allf, np.asarray(X)) for X in removals]
        ranks, lts = self.trainer.train_and_rank(h, r, t, sets, seed=self.seed)
        # lexicographic: rank worsening first, logit drop as tie-breaker (scaled tiny)
        rel = (ranks[1:] - ranks[0]).astype(float) + 1e-3 * np.tanh(lts[0] - lts[1:])
        return rel

    def explain(self, h, r, t, k):
        cand = self.idx.candidates(h)
        if len(cand) == 0:
            return []
        pre = self.promising(h, t, cand)
        rel = self._relevance(h, r, t, cand, [[c] for c in pre])
        chosen = [int(pre[int(np.argmax(rel))])]
        while len(chosen) < min(k, len(pre)):
            rest = [int(c) for c in pre if int(c) not in chosen]
            rel = self._relevance(h, r, t, cand, [chosen + [c] for c in rest])
            chosen.append(rest[int(np.argmax(rel))])
        return chosen


def make_explainers(model, kg, index, names, all_true=None, kelpie_steps=300, seed=0):
    ex = ExactExplainer(model)
    out = {}
    for n in names:
        if n.startswith("DAR"):
            v = n.split("-", 1)[1] if "-" in n else "dot"
            out[n] = DAR(model, kg, index, ex=ex, variant=v)
        elif n == "TracIn":
            out[n] = TracIn(model, kg, index, ex=ex)
        elif n == "GradCos":
            out[n] = GradCos(model, kg, index, ex=ex)
        elif n == "CRIAGE":
            out[n] = CRIAGE(model, kg, index, ex=ex)
        elif n == "Kelpie":
            out[n] = Kelpie(model, kg, index, ex=ex, steps=kelpie_steps, seed=seed, all_true=all_true)
        elif n == "Random":
            out[n] = RandomExplainer(model, kg, index, ex=ex, seed=seed)
        else:
            raise ValueError(n)
    return out
