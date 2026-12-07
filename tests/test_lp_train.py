"""Retraining protocol: a reduced training set must reuse the full run's batch order and RNG."""
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtucker.lp import train  # noqa: E402


def _toy_kg(n_ent=30, n_rel=4, n=200, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.unique(np.c_[rng.integers(0, n_ent, n), rng.integers(0, n_rel, n), rng.integers(0, n_ent, n)], axis=0)

    def er_vocab(train=None):
        d = defaultdict(list)
        for h, r, t in (tr if train is None else train):
            d[(int(h), int(r))].append(int(t))
        return d
    return SimpleNamespace(name="toy", train=tr, n_ent=n_ent, n_rel=n_rel, entities=list(range(n_ent)),
                           relations=list(range(n_rel)), train_er_vocab=er_vocab)


CFG = {"d_e": 8, "d_r": 4, "lr": 0.01, "decay": 1.0, "batch": 16, "ls": 0.1, "epochs": 3,
       "input_dropout": 0.2, "hidden_dropout1": 0.2, "hidden_dropout2": 0.2, "use_bn": True}


def _params(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def _train(kg, tr):
    return train(kg, "tucker", cfg=dict(CFG), train_triples=tr, seed=0, device="cpu", log=lambda *_: None)


def test_full_set_passed_explicitly_is_identical():
    kg = _toy_kg()
    assert torch.equal(_params(_train(kg, None)), _params(_train(kg, kg.train)))


def test_removal_only_changes_targets():
    kg = _toy_kg()
    # remove every tail of one key (zero-weight key) and one fact of another key
    k0 = tuple(kg.train[0, :2])
    mask = ~((kg.train[:, 0] == k0[0]) & (kg.train[:, 1] == k0[1]))
    mask[np.where(mask)[0][5]] = False
    m_red = _train(kg, kg.train[mask])
    m_full = _train(kg, None)
    assert torch.isfinite(_params(m_red)).all()
    # the runs differ (targets differ) but only through training signal, not a reshuffle:
    # with all targets equal again the runs coincide (covered by the test above)
    assert not torch.equal(_params(m_red), _params(m_full))
