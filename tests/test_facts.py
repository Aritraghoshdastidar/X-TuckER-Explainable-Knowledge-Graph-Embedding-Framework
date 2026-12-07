"""Tests for fact-level explainers on a tiny synthetic KG."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtucker.data import KG  # noqa: E402
from xtucker.decomposition import ExactExplainer, model_logit  # noqa: E402
from xtucker.facts import (CRIAGE, DAR, FactIndex, GradCos, Kelpie, MimicTrainer,  # noqa: E402
                           RandomExplainer, TracIn, head_reliance)
from xtucker.models import TuckerFamily  # noqa: E402


def tiny_kg(seed=0, n_ent=30, n_base_rel=3, n_facts=120):
    rng = np.random.default_rng(seed)
    rels = []
    for i in range(n_base_rel):
        rels += [f"r{i}", f"r{i}_reverse"]
    rels = sorted(rels)
    r2i = {r: i for i, r in enumerate(rels)}
    facts = set()
    while len(facts) < n_facts:
        h, t = rng.integers(0, n_ent, 2)
        if h != t:
            facts.add((int(h), int(rng.integers(0, n_base_rel)), int(t)))
    rows = []
    for h, r, t in sorted(facts):
        rows.append([h, r2i[f"r{r}"], t]); rows.append([t, r2i[f"r{r}_reverse"], h])
    arr = np.array(rows, dtype=np.int64)
    ents = [f"e{i}" for i in range(n_ent)]
    return KG("tiny", ents, rels, arr, arr[:0], arr[:4], {e: i for i, e in enumerate(ents)}, r2i)


def tiny_model(kg, seed=0):
    torch.manual_seed(seed)
    m = TuckerFamily(kg.n_ent, kg.n_rel, 8, 4, "tucker")
    m.init()
    for bn in (m.bn0, m.bn1):
        bn.running_mean.uniform_(-0.3, 0.3); bn.running_var.uniform_(0.5, 2.0)
    return m.eval()


def test_reciprocal_pairing():
    kg = tiny_kg()
    idx = FactIndex(kg)
    assert np.all(idx.pair[idx.pair] == np.arange(len(kg.train)))
    for h in range(kg.n_ent):
        c = idx.candidates(h)
        assert np.all(kg.train[c, 0] == h)
        assert len(np.unique(idx.fact_id[c])) == len(c)
    rows = idx.candidates(3)[:2]
    rem = idx.remove(rows)
    assert len(rem) == len(kg.train) - 2 * len(rows)


def test_scores_match_formulas():
    kg = tiny_kg(); m = tiny_model(kg); idx = FactIndex(kg); ex = ExactExplainer(m)
    h = int(kg.train[0, 0]); r, t = 1, 5
    cand = idx.candidates(h)
    aq = ex.head_dim_attribution([h], [r], [t])[0]
    af = ex.head_dim_attribution([h] * len(cand), kg.train[cand, 1], kg.train[cand, 2])
    dar = DAR(m, kg, idx, ex=ex, variant="dot").scores(h, r, t, cand)
    assert np.allclose(dar, (af @ aq).numpy(), atol=1e-5)
    # gradient of the logit w.r.t. e_h equals a0 * g, checked by autograd
    e = m.E.weight.detach()[h].clone().requires_grad_(True)
    Wr = torch.einsum("p,pab->ab", m.R.weight.detach()[r], m.W.detach())
    s = ((ex.a1 * ((ex.a0 * e + ex.c0) @ Wr) + ex.c1) * m.E.weight.detach()[t]).sum()
    s.backward()
    tr = TracIn(m, kg, idx, ex=ex)
    assert torch.allclose(e.grad, ex.a0 * tr.g([r], [t])[0], atol=1e-5)
    assert abs(float(s) - model_logit(m, h, r, t)) < 1e-4
    gc = GradCos(m, kg, idx, ex=ex).scores(h, r, t, cand)
    assert np.all(np.abs(gc) <= 1 + 1e-5)


def test_criage_sign():
    """Removing a fact whose gradient is aligned with the query's must lower the query score."""
    kg = tiny_kg(); m = tiny_model(kg); idx = FactIndex(kg)
    h = int(np.bincount(kg.train[:, 0]).argmax())
    cand = idx.candidates(h)
    r, t = int(kg.train[cand[0], 1]), int(kg.train[cand[0], 2])   # query = an existing fact
    rel = CRIAGE(m, kg, idx).scores(h, r, t, cand)
    assert rel[0] > 0          # the query's own fact is necessary for itself
    assert int(np.argmax(rel)) == 0


def test_explain_api_and_random():
    kg = tiny_kg(); m = tiny_model(kg); idx = FactIndex(kg)
    h = int(kg.train[0, 0])
    for E in (DAR(m, kg, idx), TracIn(m, kg, idx), CRIAGE(m, kg, idx), GradCos(m, kg, idx),
              RandomExplainer(m, kg, idx, seed=1)):
        out = E.explain(h, 0, 2, 2)
        assert len(out) == min(2, len(idx.candidates(h)))
        assert all(kg.train[o, 0] == h for o in out)
    a = RandomExplainer(m, kg, idx, seed=1).explain(h, 0, 2, 2)
    assert a == RandomExplainer(m, kg, idx, seed=1).explain(h, 0, 2, 2)
    hr = head_reliance(ExactExplainer(m), h, 0, 2)
    assert -1 <= hr <= 1


def test_kelpie_runs_and_mimic_is_consistent():
    kg = tiny_kg(); m = tiny_model(kg); idx = FactIndex(kg)
    h = int(np.bincount(kg.train[:, 0]).argmax())
    cand = idx.candidates(h)
    mt = MimicTrainer(m, kg, idx, steps=50)
    ranks, _ = mt.train_and_rank(h, 0, 2, [cand, cand], seed=0)
    assert ranks[0] == ranks[1]                       # identical fact sets -> identical mimics
    out = Kelpie(m, kg, idx, steps=30, prefilter=4).explain(h, 0, 2, 2)
    assert len(out) == 2 and len(set(out)) == 2
