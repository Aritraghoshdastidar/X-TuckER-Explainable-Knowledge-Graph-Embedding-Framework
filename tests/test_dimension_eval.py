"""Tests for the rank-based deletion evaluation (small random models, float64)."""
import os
import sys
from collections import defaultdict

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtucker.dimension_eval import (DeletionEvaluator, aggregate, verify_ig_core,  # noqa: E402
                                    verify_ig_head)
from xtucker.models import TuckerFamily  # noqa: E402


def _model(kind="tucker", d_e=8, d_r=3, use_bn=True, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TuckerFamily(30, 5, d_e, d_r, kind, use_bn=use_bn)
    m.init()
    if use_bn:
        for bn in (m.bn0, m.bn1):
            bn.running_mean.uniform_(-0.5, 0.5); bn.running_var.uniform_(0.2, 3.0)
            bn.weight.data.uniform_(0.5, 2.0); bn.bias.data.uniform_(-0.5, 0.5)
    return m.double().eval()


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _ev(m):
    at = defaultdict(set)
    at[(2, 1)] = {5, 7}
    return DeletionEvaluator(m, None, all_true=at)


@pytest.mark.parametrize("kind,d_e,d_r,bn", [("tucker", 8, 3, True), ("tucker", 6, 6, True),
                                              ("distmult", 6, 6, True), ("complex", 6, 6, False)])
def test_core_ablation_matches_masked_model(kind, d_e, d_r, bn):
    m = _model(kind, d_e, d_r, bn)
    ev = _ev(m)
    h, r, t = 2, 1, 5
    b = ev.base(h, r, t)
    for meth in ["exact", "exact_abs", "contrastive", "W_mag", "Wr_mag", "legacy_abs", "random"]:
        idx = ev.core_select(meth, h, r, t, 9, b, 20)
        L = ev.core_ablate(b, idx, [1, 5, 20])
        for row, k in zip(L, [1, 5, 20]):
            mask = torch.zeros(ev.n_units, dtype=torch.bool)
            mask[idx[:k]] = True
            W = (m.W.detach().flatten() * (~mask)).view_as(m.W)
            ref = m.logits(torch.tensor([h]), torch.tensor([r]), W)[0]
            assert torch.allclose(row, ref, atol=1e-10), meth


def test_exact_selects_largest_C():
    m = _model()
    ev = _ev(m)
    h, r, t = 2, 1, 5
    b = ev.base(h, r, t)
    C = ev.ex.explain(h, r, t).C.flatten()
    idx = ev.core_select("exact", h, r, t, 9, b, 10)
    assert torch.equal(torch.sort(idx).values, torch.sort(torch.topk(C, 10).indices).values)
    idx = ev.core_select("exact_abs", h, r, t, 9, b, 10)
    assert torch.equal(torch.sort(idx).values, torch.sort(torch.topk(C.abs(), 10).indices).values)
    # contrastive scores sum to the logit gap minus the bias gap
    c = ev.core_scores("contrastive", h, r, t, 9, b)
    con = ev.ex.contrastive(h, r, t, 9)
    assert abs(float(c.sum()) - (con.logit - con.S_bias)) < 1e-10


def test_grad_methods_are_positive_multiples_of_C():
    m = _model()
    ev = _ev(m)
    b = ev.base(2, 1, 5)
    C = ev.core_scores("exact", 2, 1, 5, 9, b)
    for meth in ["grad_x_input", "ig"]:
        s = ev.core_scores(meth, 2, 1, 5, 9, b)
        ratio = s / C
        assert float(ratio.min()) > 0 and float(ratio.max() - ratio.min()) < 1e-8


def test_grad_x_input_core_matches_autograd():
    m = _model()
    ev = _ev(m)
    h, r, t = 2, 1, 5
    W = m.W.detach().clone().requires_grad_(True)
    P = torch.sigmoid(m.logits(torch.tensor([h]), torch.tensor([r]), W)[0, t])
    (g,) = torch.autograd.grad(P, W)
    b = ev.base(h, r, t)
    assert torch.allclose((W.detach() * g).flatten(), ev.core_scores("grad_x_input", h, r, t, 9, b),
                          atol=1e-12)


def test_ig_closed_forms_match_autograd():
    m = _model()
    rc = verify_ig_core(m, 2, 1, 5, steps=400)
    assert rc["rel_err"] < 1e-3 and rc["completeness_err"] < 1e-5
    rh = verify_ig_head(m, 2, 1, 5, steps=400)
    assert rh["rel_err"] < 1e-3 and rh["completeness_err"] < 1e-5


@pytest.mark.parametrize("iv", ["xh", "eh"])
def test_head_ablation_and_exactness(iv):
    m = _model()
    ev = _ev(m)
    h, r, t = 2, 1, 5
    b = ev.base(h, r, t)
    order = torch.argsort(ev.head_scores("exact", b, t, 9, iv), descending=True)
    L = ev.head_ablate(b, order, [1, 3], iv)
    # exact attribution predicts the target-logit drop exactly for the matched intervention
    att = ev.head_scores("exact", b, t, 9, iv)
    for row, k in zip(L, [1, 3]):
        drop = float(b["logits"][t] - row[t])
        assert abs(drop - float(att[order[:k]].sum())) < 1e-10
    # and matches a direct recomputation of the network with the intervention applied
    x = b["x_h"].clone(); sel = order[:3]
    x[sel] = 0.0 if iv == "xh" else ev.ex.c0[sel]
    ref = (ev.ex.a1 * (x @ b["Wr"]) + ev.ex.c1) @ m.E.weight.detach().t()
    assert torch.allclose(L[1], ref, atol=1e-10)


def test_evaluate_query_and_aggregate_run():
    m = _model()
    ev = _ev(m)
    recs = [ev.evaluate_query(2, 1, 5, [1, 5, 20], [1, 2]),
            ev.evaluate_query(3, 2, 4, [1, 5, 20], [1, 2])]
    assert recs[0]["same_set_as_exact"]["ig"] and recs[0]["same_set_as_exact"]["grad_x_input"]
    agg = aggregate(recs, "core", list(recs[0]["core"]), [1, 5, 20])
    assert set(agg["methods"]) == set(recs[0]["core"])
    agg2 = aggregate(recs, "head", list(recs[0]["head"]["xh"]), [1, 2], key="xh")
    assert "tests" in agg2
