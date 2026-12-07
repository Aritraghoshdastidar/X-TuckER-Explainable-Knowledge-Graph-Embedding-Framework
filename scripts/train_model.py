"""Train one Tucker-family model and report filtered test metrics."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtucker.data import load_kg
from xtucker.lp import train, filtered_ranks, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kind", default="tucker")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int)
ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--out")
a = ap.parse_args()
kg = load_kg(a.data)
logf = open(a.out.replace(".pth", ".log"), "a")
def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
m = train(kg, a.kind, seed=a.seed, epochs=a.epochs, eval_every=a.eval_every, log=log, save_path=a.out)
res = {"data": a.data, "kind": a.kind, "seed": a.seed, "valid": summarize(filtered_ranks(m, kg, kg.valid)),
       "test": summarize(filtered_ranks(m, kg, kg.test))}
log(json.dumps(res))
json.dump(res, open(a.out.replace(".pth", "_metrics.json"), "w"), indent=1)
