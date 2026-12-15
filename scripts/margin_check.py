"""Is the "prior-supported predictions do not flip" result explained by prediction margins?

Prior-supported (PS) predictions may survive fact removal only because the model wins them by a
larger margin. Using the existing retraining results (no new training), this script
  1. compares the margins of M0 (logit of t minus the best filtered competitor) of PS and
     head-reliant (HR) predictions, and how well the margin alone predicts a flip;
  2. matches every PS prediction to one HR prediction with a similar margin (optimal 1:1 matching,
     caliper 0.5 logits) and compares flips in the matched pairs.

  python scripts/margin_check.py            # FB15k-237 (WN18RR has no PS predictions)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

from scripts.frequency_baseline import auc  # noqa: E402
from xtucker.data import load_kg  # noqa: E402
from xtucker.models import load_checkpoint  # noqa: E402

CALIPER = 0.5
D = "results/necessity/fb15k237"
kg = load_kg("FB15k-237")
m = load_checkpoint("checkpoints/fb15k237_tucker_ret_e200.pth", kg, "tucker", device="cuda")
P = json.load(open(f"{D}/predictions.json"))["predictions"]
ps = np.array(json.load(open(f"{D}/summary.json"))["per_prediction"]["prior_supported"], bool)
at = kg.all_true()
b = torch.as_tensor([[p["h"], p["r"], p["t"]] for p in P], device="cuda")
with torch.no_grad():
    L = m.logits(b[:, 0], b[:, 1]).cpu().numpy()
mar = np.empty(len(P))
for i, p in enumerate(P):
    s = L[i, p["t"]]
    L[i, list(at[(p["h"], p["r"])])] = -np.inf
    mar[i] = s - L[i].max()

I, J = np.where(ps)[0], np.where(~ps)[0]
cost = np.abs(mar[I][:, None] - mar[J][None])
# forbid pairs outside the caliper: a large cost, dropped after the assignment
r, c = linear_sum_assignment(np.where(cost <= CALIPER, cost, 1e3))
keep = cost[r, c] <= CALIPER
mi, mj = I[r[keep]], J[c[keep]]
res = {"n_PS": int(ps.sum()), "n_HR": int((~ps).sum()), "caliper": CALIPER,
       "median_margin_PS": float(np.median(mar[I])), "median_margin_HR": float(np.median(mar[J])),
       "n_matched_pairs": int(keep.sum()), "matched_median_margin_PS": float(np.median(mar[mi])),
       "matched_median_margin_HR": float(np.median(mar[mj])), "runs": {}}
for name, meth, k in [("DAR", "DAR-cos", 1), ("Kelpie", "Kelpie", 1), ("GradCos", "GradCos", 1), ("Random", "Random", 1),
                      ("DAR", "DAR-cos", 3), ("Kelpie", "Kelpie", 3), ("GradCos", "GradCos", 3), ("Random", "Random", 3),
                      ("Seed", "control_s1", 0)]:
    f = np.array(json.load(open(f"{D}/retrain_{meth}_k{k}.json"))["ranks"]) > 1
    a_, b_ = int(f[I].sum()), int(f[J].sum())
    x, y = int(f[mi].sum()), int(f[mj].sum())
    n = len(mi)
    res["runs"][f"{name}_k{k}"] = {
        "flips_PS": a_, "flips_HR": b_, "fisher_p": float(fisher_exact([[a_, len(I) - a_], [b_, len(J) - b_]])[1]),
        "auc_small_margin_predicts_flip": auc(-mar, f),
        "matched_flips_PS": x, "matched_flips_HR": y, "matched_fisher_p": float(fisher_exact([[x, n - x], [y, n - y]])[1])}
json.dump(res, open(f"{D}/margin_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
