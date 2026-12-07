"""Exactness tests: the decomposition must reproduce model.logits() for every family member."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtucker.decomposition import ExactExplainer, model_logit  # noqa: E402
from xtucker.models import TuckerFamily  # noqa: E402



@pytest.fixture(autouse=True)
def _float64():
    """Tests in float64 so tolerances are tight; restored afterwards."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _random_model(kind, d_e, d_r, use_bn, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TuckerFamily(50, 7, d_e, d_r, kind, use_bn=use_bn)
    m.init()
    if use_bn:   # give BN non-trivial frozen statistics and affine params
        for bn in (m.bn0, m.bn1):
            bn.running_mean.uniform_(-0.5, 0.5); bn.running_var.uniform_(0.2, 3.0)
            bn.weight.data.uniform_(0.5, 2.0); bn.bias.data.uniform_(-0.5, 0.5)
    return m.double().eval()


CASES = [("tucker", 16, 16, True), ("tucker", 16, 5, True),   # d_r != d_e (WN18RR-like)
         ("distmult", 12, 12, True), ("complex", 12, 12, False), ("tucker", 10, 4, False)]


@pytest.mark.parametrize("kind,d_e,d_r,use_bn", CASES)
def test_exact_logit(kind, d_e, d_r, use_bn):
    m = _random_model(kind, d_e, d_r, use_bn)
    ex = ExactExplainer(m)
    for h, r, t in [(0, 0, 1), (3, 6, 49), (17, 2, 17), (49, 5, 0)]:
        d = ex.explain(h, r, t)
        assert abs(d.logit - model_logit(m, h, r, t)) < 1e-10
        assert abs(float(d.C.sum()) + d.S_bias - d.logit) < 1e-10
        # marginals are consistent
        for A in (d.A_rel, d.A_head, d.A_tail):
            assert abs(float(A.sum()) - (d.S_head + d.S_prior)) < 1e-10


@pytest.mark.parametrize("kind,d_e,d_r,use_bn", CASES)
def test_batched_sources_match(kind, d_e, d_r, use_bn):
    m = _random_model(kind, d_e, d_r, use_bn)
    ex = ExactExplainer(m)
    h, r, t = torch.tensor([0, 3, 9]), torch.tensor([1, 6, 2]), torch.tensor([4, 4, 30])
    sh, sp, sb = ex.sources(h, r, t)
    for i in range(3):
        d = ex.explain(int(h[i]), int(r[i]), int(t[i]))
        assert abs(float(sh[i]) - d.S_head) < 1e-10
        assert abs(float(sp[i]) - d.S_prior) < 1e-10
        assert abs(float(sb[i]) - d.S_bias) < 1e-10
    alpha = ex.head_dim_attribution(h, r, t)
    assert torch.allclose(alpha.sum(1), sh)


def test_linear_in_core():
    """Zeroing a set S of core entries changes the logit by exactly -sum_{S} C (eval mode)."""
    m = _random_model("tucker", 8, 3, True)
    ex = ExactExplainer(m)
    h, r, t = 2, 4, 11
    d = ex.explain(h, r, t)
    mask = torch.rand_like(m.W) < 0.3
    W_abl = m.W.detach() * (~mask)
    got = model_logit(m, h, r, t, W_abl)
    assert abs(got - (d.logit - float(d.C[mask].sum()))) < 1e-10


def test_contrastive_exact():
    m = _random_model("tucker", 8, 3, True)
    ex = ExactExplainer(m)
    c = ex.contrastive(1, 2, 3, 4)
    assert abs(c.logit - (model_logit(m, 1, 2, 3) - model_logit(m, 1, 2, 4))) < 1e-10
    assert abs(float(c.C.sum()) + c.S_bias - c.logit) < 1e-10


def test_legacy_reshape_was_wrong():
    """The legacy reshape(d_e, d_r, d_e) contraction is NOT the model's trilinear term."""
    m = _random_model("tucker", 8, 8, False)
    e = m.E.weight.detach(); w = m.R.weight.detach()
    legacy = torch.einsum("ijk,i,j,k->", m.W.detach().reshape(8, 8, 8), e[1], w[2], e[3])
    assert abs(float(legacy) - model_logit(m, 1, 2, 3)) > 1e-6


def test_complex_core_matches_complex_score():
    m = _random_model("complex", 12, 12, False)
    k = 6
    e = m.E.weight.detach(); w = m.R.weight.detach()
    h = torch.complex(e[1, :k], e[1, k:]); r = torch.complex(w[2, :k], w[2, k:])
    t = torch.complex(e[3, :k], e[3, k:])
    ref = torch.real((h * r * torch.conj(t)).sum())
    assert abs(float(ref) - model_logit(m, 1, 2, 3)) < 1e-10


def test_reference_point_keeps_exactness():
    m = _random_model("tucker", 10, 4, True)
    base = ExactExplainer(m)
    for ref in ("zero", "bn_mean", "entity_mean"):
        ex = ExactExplainer(m, reference=ref)
        d = ex.explain(1, 2, 3)
        assert abs(d.logit - model_logit(m, 1, 2, 3)) < 1e-10
        assert abs((d.S_head + d.S_prior) - (base.explain(1, 2, 3).S_head + base.explain(1, 2, 3).S_prior)) < 1e-10
        sh, sp, sb = ex.sources(torch.tensor([1]), torch.tensor([2]), torch.tensor([3]))
        assert abs(float(sh[0]) - d.S_head) < 1e-10 and abs(float(sp[0]) - d.S_prior) < 1e-10
    # the reference head itself has zero head-specific evidence
    ex = ExactExplainer(m, reference="bn_mean")
    with torch.no_grad():
        m.E.weight[5] = m.bn0.running_mean
    assert abs(ExactExplainer(m, reference="bn_mean").explain(5, 2, 3).S_head) < 1e-10


@pytest.mark.parametrize("kind,d_e,d_r,use_bn", CASES)
def test_centred_sources_preserve_ranking(kind, d_e, d_r, use_bn):
    """Sources with e_t - mean(E) differ from the raw sources by a per-query constant only."""
    m = _random_model(kind, d_e, d_r, use_bn)
    ex = ExactExplainer(m)
    E = m.E.weight.detach()
    n = E.shape[0]
    h, r = torch.full((n,), 3), torch.full((n,), 5)
    raw = ex.sources(h, r, torch.arange(n))
    cen = ex.sources_for_tail_vectors(h, r, E - E.mean(0))
    centred_logit = sum(cen)
    full = m.logits(torch.tensor([3]), torch.tensor([5]))[0]
    assert torch.allclose(centred_logit, full - full.mean(), atol=1e-10)
    for a, b in zip(raw, cen):
        d = a - b
        assert torch.allclose(d, d[0].expand_as(d), atol=1e-10)
        assert abs(float(b.mean())) < 1e-10
