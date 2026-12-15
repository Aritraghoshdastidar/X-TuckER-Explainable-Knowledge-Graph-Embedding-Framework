"""The Tucker family of knowledge-graph embedding models, in one parameterisation.

Every model here scores a query (h, r, ?) against all tails t as

    logit(h, r, t) = sum_b  [ psi( phi(e_h)^T  W_r ) ]_b * e_t[b]
    W_r[a, b]      = sum_p  w_r[p] * G[p, a, b]

where G in R^{d_r x d_e x d_e} is the core tensor (stored relation-first, exactly as in
the official TuckER code), phi = BN0 and psi = BN1 (or identities when use_bn=False).

* TuckER   : G is a learned dense core (Balazevic et al., 2019).
* DistMult : G is the fixed super-diagonal tensor, G[p,a,b] = 1 iff p=a=b (d_r = d_e).
* ComplEx  : G is the fixed sparse tensor encoding Re(<h, r, conj(t)>) on [Re; Im]
             real embeddings of size 2k (d_r = d_e = 2k).

Balazevic et al. (2019, Sec. 5) show DistMult, ComplEx, RESCAL and SimplE are special
cases of TuckER with constrained cores; this module makes that concrete so the same
exact-decomposition code (xtucker.decomposition) applies to every member.

The parameter names (E, R, W, bn0, bn1) match the official implementation, so the
original TuckER checkpoints load with strict=True.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import xavier_normal_


def distmult_core(d: int) -> torch.Tensor:
    G = torch.zeros(d, d, d)
    idx = torch.arange(d)
    G[idx, idx, idx] = 1.0
    return G


def complex_core(k: int) -> torch.Tensor:
    """Core for ComplEx with embeddings laid out as [Re (k) ; Im (k)].

    Re(<h, r, conj(t)>) = sum_i  hR rR tR + hI rR tI + hR rI tI - hI rI tR
    indices (p, a, b) = (relation, head, tail).
    """
    d = 2 * k
    G = torch.zeros(d, d, d)
    i = torch.arange(k)
    G[i, i, i] = 1.0                 # rR hR tR
    G[i, k + i, k + i] = 1.0         # rR hI tI
    G[k + i, i, k + i] = 1.0         # rI hR tI
    G[k + i, k + i, i] = -1.0        # rI hI tR
    return G


class TuckerFamily(nn.Module):
    def __init__(self, n_ent: int, n_rel: int, d_e: int, d_r: int, kind: str = "tucker",
                 input_dropout: float = 0.3, hidden_dropout1: float = 0.4,
                 hidden_dropout2: float = 0.5, use_bn: bool = True):
        super().__init__()
        self.kind = kind
        self.d_e, self.d_r = d_e, d_r
        self.use_bn = use_bn
        self.E = nn.Embedding(n_ent, d_e)
        self.R = nn.Embedding(n_rel, d_r)
        if kind == "tucker":
            self.W = nn.Parameter(torch.tensor(np.random.uniform(-1, 1, (d_r, d_e, d_e)),
                                               dtype=torch.float))
        elif kind == "distmult":
            assert d_e == d_r
            self.register_buffer("W", distmult_core(d_e))
        elif kind == "complex":
            assert d_e == d_r and d_e % 2 == 0
            self.register_buffer("W", complex_core(d_e // 2))
        else:
            raise ValueError(kind)
        self.input_dropout = nn.Dropout(input_dropout)
        self.hidden_dropout1 = nn.Dropout(hidden_dropout1)
        self.hidden_dropout2 = nn.Dropout(hidden_dropout2)
        if use_bn:
            self.bn0 = nn.BatchNorm1d(d_e)
            self.bn1 = nn.BatchNorm1d(d_e)
        else:
            self.bn0 = nn.Identity()
            self.bn1 = nn.Identity()

    def init(self):
        xavier_normal_(self.E.weight.data)
        xavier_normal_(self.R.weight.data)

    def hidden(self, e1_idx, r_idx, W=None):
        """Query representation q(h, r) in R^{d_e}; logits = q @ E^T."""
        W = self.W if W is None else W
        e1 = self.E(e1_idx)
        x = self.input_dropout(self.bn0(e1)).view(-1, 1, self.d_e)
        r = self.R(r_idx)
        W_mat = torch.mm(r, W.view(self.d_r, -1)).view(-1, self.d_e, self.d_e)
        W_mat = self.hidden_dropout1(W_mat)
        x = torch.bmm(x, W_mat).view(-1, self.d_e)
        return self.hidden_dropout2(self.bn1(x))

    def logits(self, e1_idx, r_idx, W=None):
        return self.hidden(e1_idx, r_idx, W) @ self.E.weight.t()

    def forward(self, e1_idx, r_idx):
        """Probabilities, identical to the official TuckER forward()."""
        return torch.sigmoid(self.logits(e1_idx, r_idx))


# Hyper-parameters from Balazevic et al. (2019), Table 5, plus 1-N baselines.
CONFIGS = {
    ("FB15k-237", "tucker"): dict(d_e=200, d_r=200, lr=0.0005, decay=1.0, input_dropout=0.3,
                                  hidden_dropout1=0.4, hidden_dropout2=0.5, ls=0.1, epochs=500,
                                  batch=128, use_bn=True),
    ("WN18RR", "tucker"): dict(d_e=200, d_r=30, lr=0.003, decay=1.0, input_dropout=0.2,
                               hidden_dropout1=0.2, hidden_dropout2=0.3, ls=0.1, epochs=500,
                               batch=128, use_bn=True),
    ("FB15k-237", "distmult"): dict(d_e=200, d_r=200, lr=0.003, decay=0.995, input_dropout=0.2,
                                    hidden_dropout1=0.0, hidden_dropout2=0.3, ls=0.1, epochs=300,
                                    batch=128, use_bn=True),
    ("WN18RR", "distmult"): dict(d_e=200, d_r=200, lr=0.003, decay=0.995, input_dropout=0.2,
                                 hidden_dropout1=0.0, hidden_dropout2=0.3, ls=0.1, epochs=300,
                                 batch=128, use_bn=True),
    ("FB15k-237", "complex"): dict(d_e=200, d_r=200, lr=0.003, decay=0.995, input_dropout=0.2,
                                   hidden_dropout1=0.0, hidden_dropout2=0.3, ls=0.1, epochs=300,
                                   batch=128, use_bn=False),
    ("WN18RR", "complex"): dict(d_e=200, d_r=200, lr=0.003, decay=0.995, input_dropout=0.2,
                                hidden_dropout1=0.0, hidden_dropout2=0.3, ls=0.1, epochs=300,
                                batch=128, use_bn=False),
}
# CoDEx-M (third dataset): the FB15k-237 recipe, fixed before training and not tuned.
for _k in ("tucker", "distmult", "complex"):
    CONFIGS[("CoDEx-M", _k)] = dict(CONFIGS[("FB15k-237", _k)])


def build_model(kg, kind, cfg):
    return TuckerFamily(kg.n_ent, kg.n_rel, cfg["d_e"], cfg["d_r"], kind,
                        cfg["input_dropout"], cfg["hidden_dropout1"], cfg["hidden_dropout2"],
                        cfg["use_bn"])


def load_checkpoint(path, kg, kind="tucker", cfg=None, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    if cfg is None:
        cfg = ck.get("config") if isinstance(ck, dict) and "config" in ck else CONFIGS[(kg.name, kind)]
    kind = ck.get("kind", kind) if isinstance(ck, dict) else kind
    m = build_model(kg, kind, cfg)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()
