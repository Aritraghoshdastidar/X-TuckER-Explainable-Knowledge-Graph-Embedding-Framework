"""Filtered LP metrics + exactness of the decomposition on every test triple."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from xtucker.data import load_kg
from xtucker.models import load_checkpoint
from xtucker.lp import filtered_ranks, summarize
from xtucker.decomposition import ExactExplainer

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--ckpt"); ap.add_argument("--kind", default="tucker")
ap.add_argument("--out")
a = ap.parse_args()
kg = load_kg(a.data); m = load_checkpoint(a.ckpt, kg, a.kind, device="cuda")
ranks = filtered_ranks(m, kg, kg.test)
res = {"dataset": a.data, "kind": a.kind, "test_filtered": summarize(ranks)}
# exactness on all test triples
ex = ExactExplainer(m); T = torch.as_tensor(kg.test, device="cuda")
errs = []; shares = []
for s in range(0, len(T), 256):
    b = T[s:s+256]
    sh, sp, sb = ex.sources(b[:,0], b[:,1], b[:,2])
    ref = m.logits(b[:,0], b[:,1]).gather(1, b[:,2:3]).squeeze(1)
    errs.append((sh+sp+sb-ref).abs().cpu())
    tot = sh.abs()+sp.abs()+sb.abs()
    shares.append(torch.stack([sh.abs()/tot, sp.abs()/tot, sb.abs()/tot],1).cpu())
errs = torch.cat(errs); shares = torch.cat(shares)
res["exactness_abs_err"] = {"max": float(errs.max()), "mean": float(errs.mean())}
res["source_share_mean"] = dict(zip(["head","prior","bias"], shares.mean(0).tolist()))
print(json.dumps(res, indent=1))
if a.out: json.dump(res, open(a.out, "w"), indent=1)
