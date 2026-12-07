"""Training (1-N scoring, as in TuckER) and filtered link-prediction evaluation."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from .models import CONFIGS, build_model


@torch.no_grad()
def filtered_ranks(model, kg, triples, batch=512, all_true=None):
    """Filtered rank of the true tail for each (h, r, t) row (reciprocal relations cover heads)."""
    model.eval()
    dev = model.E.weight.device
    all_true = kg.all_true() if all_true is None else all_true
    ranks = np.empty(len(triples), dtype=np.int64)
    for s in range(0, len(triples), batch):
        b = torch.as_tensor(triples[s:s + batch], device=dev)
        scores = model.logits(b[:, 0], b[:, 1])
        tgt = scores[torch.arange(len(b)), b[:, 2]].clone()
        for i, (h, r, t) in enumerate(b.tolist()):
            others = [x for x in all_true[(h, r)] if x != t]
            if others:
                scores[i, others] = -float("inf")
        # rank = 1 + #entities strictly better (optimistic on exact ties, which are rare for trained
        # float32 models; the head-agnostic ranks in the analysis scripts count ties pessimistically)
        better = (scores > tgt[:, None]).sum(1)
        ranks[s:s + len(b)] = (better + 1).cpu().numpy()
    return ranks


def summarize(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    return {"MRR": float(np.mean(1 / ranks)), "H@1": float(np.mean(ranks <= 1)),
            "H@3": float(np.mean(ranks <= 3)), "H@10": float(np.mean(ranks <= 10)),
            "n": int(len(ranks))}


def train(kg, kind="tucker", cfg=None, train_triples=None, seed=0, device="cuda",
          epochs=None, log=print, eval_every=0, save_path=None):
    """Train a Tucker-family model with the original TuckER recipe (1-N BCE + label smoothing).

    train_triples: optional (N,3) array to train on instead of kg.train (used for the
    necessary-explanation retraining protocol, where explanation facts are removed).
    """
    cfg = dict(CONFIGS[(kg.name, kind)] if cfg is None else cfg)
    if epochs is not None:
        cfg["epochs"] = epochs
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(kg, kind, cfg).to(device)
    model.init()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, cfg["decay"]) if cfg["decay"] != 1.0 else None
    # The (h, r) query keys and their order always come from the FULL training set, so that a
    # retrain on a reduced set (facts removed) sees exactly the same minibatch order, shapes and
    # random-number stream as the full-data run; only the targets of the affected keys differ.
    # Keys whose tails were all removed stay in the batch with zero loss weight.
    er_full = kg.train_er_vocab(None)
    er = er_full if train_triples is None else kg.train_er_vocab(train_triples)
    keys_np = np.array(list(er_full.keys()), dtype=np.int64)
    n_ent = kg.n_ent
    # CSR layout of (h, r) -> true tails, on the GPU, so targets are built by scatter.
    tails = [np.asarray(er.get(tuple(k), []), dtype=np.int64) for k in keys_np]
    lens = np.array([len(x) for x in tails], dtype=np.int64)
    ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(lens)]), device=device)
    flat = torch.as_tensor(np.concatenate(tails), device=device)
    keys = torch.as_tensor(keys_np, device=device)
    lens_t = torch.as_tensor(lens, device=device)
    bce = torch.nn.BCEWithLogitsLoss()
    bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")
    g = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(keys), generator=g).to(device)
        tot = 0.0
        for s in range(0, len(keys), cfg["batch"]):
            bi = perm[s:s + cfg["batch"]]
            kb_t = keys[bi]
            bl = lens_t[bi]
            row = torch.repeat_interleave(torch.arange(len(bi), device=device), bl)
            start = torch.repeat_interleave(ptr[bi], bl)
            off = torch.arange(len(row), device=device) - torch.repeat_interleave(
                torch.cumsum(bl, 0) - bl, bl)
            tgt = torch.zeros(len(bi), n_ent, device=device)
            tgt[row, flat[start + off]] = 1.0
            if cfg["ls"]:
                tgt = (1.0 - cfg["ls"]) * tgt + 1.0 / n_ent
            opt.zero_grad(set_to_none=True)
            out = model.logits(kb_t[:, 0], kb_t[:, 1])
            w = (bl > 0)
            if bool(w.all()):          # identical to the full-data computation
                loss = bce(out, tgt)
            else:                      # keys with no remaining tails contribute nothing
                loss = (bce_none(out, tgt) * w[:, None]).sum() / (w.sum().clamp(min=1) * n_ent)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(bi)
        if sched:
            sched.step()
        if ep == 1 or ep % 25 == 0 or ep == cfg["epochs"]:
            msg = f"[{kg.name}/{kind}/seed{seed}] epoch {ep}/{cfg['epochs']} loss {float(tot)/len(keys):.6f} ({time.time()-t0:.0f}s)"
            if eval_every and ep % eval_every == 0:
                msg += " valid " + json.dumps(summarize(filtered_ranks(model, kg, kg.valid)))
            log(msg)
    model.eval()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "kind": kind, "config": cfg,
                    "seed": seed}, save_path)
    return model
