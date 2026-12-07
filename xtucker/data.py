"""Dataset loading for link prediction (FB15k-237, WN18RR) with reciprocal relations.

Index convention matches the original TuckER code (Balazevic et al., 2019):
entities and relations are indexed in sorted order over train+valid+test, and every
triple (h, r, t) is augmented with its reciprocal (t, r_reverse, h).
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _read(path, reverse=True):
    with open(path, "r", encoding="utf-8") as f:
        rows = [line.split() for line in f.read().strip().split("\n")]
    if reverse:
        rows = rows + [[t, r + "_reverse", h] for h, r, t in rows]
    return rows


@dataclass
class KG:
    name: str
    entities: list
    relations: list
    train: np.ndarray            # (N, 3) int64, includes reciprocals
    valid: np.ndarray
    test: np.ndarray
    ent2id: dict = field(default_factory=dict)
    rel2id: dict = field(default_factory=dict)

    @property
    def n_ent(self):
        return len(self.entities)

    @property
    def n_rel(self):
        return len(self.relations)

    def all_true(self):
        """(h, r) -> set of true tails over train+valid+test (for filtered ranking)."""
        d = defaultdict(set)
        for arr in (self.train, self.valid, self.test):
            for h, r, t in arr:
                d[(int(h), int(r))].add(int(t))
        return d

    def train_er_vocab(self, train=None):
        train = self.train if train is None else train
        d = defaultdict(list)
        for h, r, t in train:
            d[(int(h), int(r))].append(int(t))
        return d

    def inverse_relation(self, r: int) -> int:
        name = self.relations[r]
        other = name[: -len("_reverse")] if name.endswith("_reverse") else name + "_reverse"
        return self.rel2id[other]


def load_kg(name: str, root: str = DATA_ROOT) -> KG:
    d = os.path.join(root, name)
    tr, va, te = (_read(os.path.join(d, f"{s}.txt")) for s in ("train", "valid", "test"))
    allrows = tr + va + te
    entities = sorted({x[0] for x in allrows} | {x[2] for x in allrows})
    relations = sorted({x[1] for x in allrows})
    e2i = {e: i for i, e in enumerate(entities)}
    r2i = {r: i for i, r in enumerate(relations)}

    def enc(rows):
        return np.array([[e2i[h], r2i[r], e2i[t]] for h, r, t in rows], dtype=np.int64)

    return KG(name, entities, relations, enc(tr), enc(va), enc(te), e2i, r2i)
