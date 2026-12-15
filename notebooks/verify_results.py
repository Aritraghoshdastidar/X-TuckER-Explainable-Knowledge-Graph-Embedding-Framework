# %% [markdown]
# # X-TuckER v2 — end-to-end verification of every paper result
#
# This notebook re-derives the numbers in `paper/ieee/main.tex` from the trained checkpoints and
# the saved experiment outputs, and checks each one. Every check prints **PASS** or **FAIL**, and
# the last cell lists all of them.
#
# **Independence.** Each quantity is recomputed with code written here: plain PyTorch/NumPy/SciPy
# on the raw model parameters and the raw dataset files. The `xtucker` library and `scripts/`
# produced the results being checked, so the only things imported from them are:
# * `load_kg` and `load_checkpoint`, to read the data and the weights;
# * `xtucker.lp.train`, only in the optional retraining cell (§8), where the point is to
#   re-run the training procedure and get bit-identical results.
#
# **What is verified**
#
# | § | Paper claim | Recomputed from | Compared with |
# |---|---|---|---|
# | 1 | Data and checkpoints are the ones used | file bytes | `checksums.sha256` |
# | 2 | Link-prediction metrics (Table I) | checkpoints, own filtered ranking | `results/verify_*.json`, `tab_lp.tex` |
# | 3 | Exactness of the decomposition, BN folded (Table I, Prop. 1) | own BN-affine algebra | `model.logits` |
# | 4 | Prior support, centred source shares (Table II) | own decomposition, all test queries, 9 models | `results/sources/*`, `tab_sources.tex`, macros |
# | 5 | Head invariance and agreement (Table II) | own re-run of the random-head test | `results/invariance/*`, macros |
# | 5b | Counting baseline; prior against counts (Table II, Fig. 1) | own counts from the raw training triples | `results/frequency/*`, macros |
# | 6 | IG and Grad×Input are positive multiples of C (Sect. III) | autograd | closed form |
# | 7 | Dimension-level deletion (Table III) | own core ablation through `model.logits(W=W')` | `results/dim/*`, `tab_dims.tex`, macros |
# | 8 | Fact-level necessity by retraining (Table IV), margin check | saved retrain ranks, own McNemar/Holm, own prior support | `results/necessity/*`, `tab_facts.tex`, macros |
# | 9 | Worked example cards (Sect. V) | own decomposition | numbers quoted in the text |
#
# **Runtime** (measured on an RTX 4050 Laptop GPU): about 35 min with `QUICK = True`, and about
# an hour or more with `QUICK = False` (larger samples in §5–§7). `RUN_RETRAIN = True` adds one full 200-epoch
# retrain, about 25 min on WN18RR and 70 min on FB15k-237, and checks that it reproduces the saved
# ranks bit for bit.
#
# **Run:** from the repository root, `jupyter nbconvert --to notebook --execute --inplace notebooks/verify_results.ipynb`,
# or open the notebook and run all cells.

# %%
# ---------------------------------------------------------------- configuration
QUICK = True            # False: bigger samples for the per-query re-computations (§5, §7)
RUN_RETRAIN = False     # True: re-run one full retrain from §8 and compare ranks bit for bit
RETRAIN_DATASET, RETRAIN_METHOD, RETRAIN_K = "wn18rr", "DAR-cos", 1   # the configuration to re-run
DEVICE = "cuda"
SEED = 0

N_INV = 2000 if QUICK else 10**9     # head-invariance queries recomputed per model (all if large)
N_DIM = 60 if QUICK else 300         # dimension-deletion queries recomputed per dataset
N_GRAD = 5 if QUICK else 20          # autograd IG / Grad×Input checks per dataset

# %%
import hashlib, json, os, re, sys, time
from collections import defaultdict

import numpy as np
import torch
from scipy import stats as st

ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from xtucker.data import load_kg              # data reading only
from xtucker.models import load_checkpoint    # weight loading only

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("root   :", ROOT)
print("python :", sys.version.split()[0], "| torch", torch.__version__, "| numpy", np.__version__)
print("device :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (slow)")
if not torch.cuda.is_available():
    DEVICE = "cpu"

RESULTS = []          # (section, check, status, detail)


def check(section, name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    RESULTS.append((section, name, status, detail))
    print(f"[{status}] {section} | {name}" + (f"  ({detail})" if detail else ""))
    return ok


def close(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def jload(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


# paper macros and generated tables, exactly as LaTeX sees them
MACROS = dict(re.findall(r"\\newcommand\{\\num(\w+)\}\{(.*)\}", open("paper/generated/numbers.tex", encoding="utf-8").read()))


def macro_num(key):
    """Numeric value of a macro such as '45\\%' or '0.25' or '7.6e-06'."""
    v = MACROS[key].replace("\\%", "").replace(",", "").replace("$", "")
    sci = re.match(r"(-?\d+\.?\d*)\\times10\^\{(-?\d+)\}", v)          # e.g. 1.5\times10^{-5}
    if sci:
        return float(sci.group(1)) * 10 ** int(sci.group(2))
    return float(re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", v)[0])


def table_rows(name):
    rows = []
    for line in open(f"paper/generated/{name}.tex", encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("\\midrule"):
            continue
        rows.append([c.strip() for c in line.rstrip("\\").rstrip().rstrip("\\").split("&")])
    return rows


def cell_num(c):
    m = re.findall(r"-?\d+\.?\d*", c.replace("$", ""))
    return float(m[0]) if m else None


T0 = time.time()
print(len(MACROS), "paper macros loaded")

# %% [markdown]
# ## 1. Data and checkpoints are the ones the paper used
# The SHA-256 of every dataset split and checkpoint must match `checksums.sha256`.

# %%
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


for line in open("checksums.sha256"):
    digest, path = line.split()
    path = path.lstrip("*")
    ok = os.path.exists(path) and sha256(path) == digest
    check("1 files", path, ok, "" if ok else "missing or different bytes")

# %% [markdown]
# ## 2. Link-prediction metrics (Table I)
# Filtered ranking, written here from scratch:
# * the dataset files are read directly, with reciprocal triples `(t, r_reverse, h)` added as in TuckER;
# * the filter set is every true tail of `(h, r)` in train ∪ valid ∪ test except `t`;
# * rank = 1 + the number of candidates scoring strictly higher.

# %%
DATASETS = [("FB15k-237", "fb15k237"), ("WN18RR", "wn18rr"), ("CoDEx-M", "codexm")]
DATASETS2 = DATASETS[:2]      # Table III and the retraining study do not include CoDEx-M
KINDS = ["tucker", "distmult", "complex"]
KG = {d: load_kg(d) for d, _ in DATASETS}


def read_split(path):
    rows = [l.split() for l in open(path, encoding="utf-8").read().strip().split("\n")]
    return rows + [[t, r + "_reverse", h] for h, r, t in rows]


INDEP = {}
for d, s in DATASETS:
    raw = {sp: read_split(f"data/{d}/{sp}.txt") for sp in ("train", "valid", "test")}
    ents = sorted({x[0] for v in raw.values() for x in v} | {x[2] for v in raw.values() for x in v})
    rels = sorted({x[1] for v in raw.values() for x in v})
    e2i, r2i = {e: i for i, e in enumerate(ents)}, {r: i for i, r in enumerate(rels)}
    arr = {sp: np.array([[e2i[h], r2i[r], e2i[t]] for h, r, t in v], dtype=np.int64) for sp, v in raw.items()}
    true = defaultdict(set)
    for v in arr.values():
        for h, r, t in v:
            true[(int(h), int(r))].add(int(t))
    INDEP[d] = dict(arr=arr, true=true, ents=ents, rels=rels)
    kg = KG[d]
    check("2 data", f"{d}: independent parse matches the library's index arrays",
          all(np.array_equal(arr[sp], getattr(kg, sp)) for sp in arr) and ents == kg.entities and rels == kg.relations,
          f"{len(ents)} entities, {len(rels)} relations (with reverses), {len(arr['test'])} test queries")

MODELS = {}
for d, s in DATASETS:
    for k in KINDS:
        MODELS[(s, k)] = load_checkpoint(f"checkpoints/{s}_{k}_s0.pth", KG[d], k, device=DEVICE).eval()


@torch.no_grad()
def filtered_rank_rows(L, ts, filters):
    """L: (n, n_ent) scores; ts: (n,) targets; filters: list of iterables. Optimistic on ties."""
    L = L.clone()
    for i, f in enumerate(filters):
        f = [x for x in f if x != int(ts[i])]
        if f:
            L[i, f] = -float("inf")
    tgt = L[torch.arange(len(ts)), ts]
    return ((L > tgt[:, None]).sum(1) + 1).cpu().numpy()


@torch.no_grad()
def all_ranks(model, d, triples, batch=512):
    true = INDEP[d]["true"]
    out = []
    for s0 in range(0, len(triples), batch):
        b = torch.as_tensor(triples[s0:s0 + batch], device=DEVICE)
        L = model.logits(b[:, 0], b[:, 1])
        out.append(filtered_rank_rows(L, b[:, 2], [true[(int(h), int(r))] for h, r, _ in b.tolist()]))
    return np.concatenate(out)


RANKS = {}
lp_rows = table_rows("tab_lp")
row_i = 0
for d, s in DATASETS:
    for k in KINDS:
        r = all_ranks(MODELS[(s, k)], d, INDEP[d]["arr"]["test"])
        RANKS[(s, k)] = r
        mine = {"MRR": np.mean(1 / r), "H@1": np.mean(r <= 1), "H@3": np.mean(r <= 3), "H@10": np.mean(r <= 10)}
        saved = jload(f"results/verify_{s}_{k}.json")["test_filtered"]
        tab = [cell_num(c) for c in lp_rows[row_i][2:6]]
        row_i += 1
        check("2 LP", f"{d} {k}: MRR/H@1/H@3/H@10 = saved json",
              all(close(mine[m], saved[m], 1e-6) for m in mine),
              " ".join(f"{m}={mine[m]:.4f}" for m in mine))
        check("2 LP", f"{d} {k}: Table I row", all(close(mine[m], v, 5e-4) for m, v in zip(mine, tab)),
              f"table {tab}")

# %% [markdown]
# ## 3. Exactness of the decomposition, BatchNorm included
# In eval mode, `BN(z) = a ⊙ z + c` with `a = γ/√(σ²+ε)` and `c = β − a ⊙ μ`. This is computed
# here from the raw BN buffers; ComplEx has no BN, so `a = 1` and `c = 0`. Then:
#
# `logit = Σ_{p,a,b} G[p,a,b] w_r[p] x_h[a] (a1 ⊙ e_t)[b] + c1·e_t`, with `x_h = a0 ⊙ e_h + c0`,
#
# split with the mean-entity reference `ref = mean(E)` into `S_head + S_prior + S_bias`:
# * `S_head` uses `x_h − p0`;
# * `S_prior` uses `p0 = a0 ⊙ ref + c0`;
# * `S_bias = c1·e_t`.
#
# This is checked against the model's own forward pass on every test query, and against the full
# `C` tensor on 200 sampled queries.

# %%
def bn_affine_indep(bn, d):
    if isinstance(bn, torch.nn.BatchNorm1d):
        a = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        return a, bn.bias.detach() - a * bn.running_mean
    return torch.ones(d, device=DEVICE), torch.zeros(d, device=DEVICE)


class Indep:
    """Independent re-implementation of the exact decomposition (mean-entity reference)."""

    def __init__(self, m, ref="entity_mean"):
        self.m = m
        self.E, self.R, self.G = m.E.weight.detach(), m.R.weight.detach(), m.W.detach()
        self.a0, self.c0 = bn_affine_indep(m.bn0, m.d_e)
        self.a1, self.c1 = bn_affine_indep(m.bn1, m.d_e)
        self.ref = self.E.mean(0) if ref == "entity_mean" else torch.zeros(m.d_e, device=DEVICE)
        self.p0 = self.a0 * self.ref + self.c0

    def Wr(self, r):                               # (n, d_e, d_e)
        return torch.einsum("np,pab->nab", self.R[r], self.G)

    def sources(self, h, r, et):
        """S_head, S_prior, S_bias for tail vectors et (n, d_e)."""
        Wr, tt = self.Wr(r), self.a1 * et
        sh = torch.einsum("na,nab,nb->n", self.a0 * (self.E[h] - self.ref), Wr, tt)
        sp = torch.einsum("a,nab,nb->n", self.p0, Wr, tt)
        return sh, sp, et @ self.c1

    def logits_all(self, h, r):
        x = self.a0 * self.E[h] + self.c0
        u = torch.einsum("na,nab->nb", x, self.Wr(r))
        return (self.a1 * u + self.c1) @ self.E.t()

    def C(self, h, r, t, foil=None):
        x = self.a0 * self.E[h] + self.c0
        et = self.E[t] if foil is None else self.E[t] - self.E[foil]
        return torch.einsum("pab,p,a,b->pab", self.G, self.R[r], x, self.a1 * et)


IND = {key: Indep(m) for key, m in MODELS.items()}
EXACT_ERR = []
with torch.no_grad():
    for (s, k), m in MODELS.items():
        d = [x for x, y in DATASETS if y == s][0]
        T = torch.as_tensor(INDEP[d]["arr"]["test"], device=DEVICE)
        ix = IND[(s, k)]
        err_src = err_fwd = 0.0
        for s0 in range(0, len(T), 1024):
            b = T[s0:s0 + 1024]
            ref = m.logits(b[:, 0], b[:, 1]).gather(1, b[:, 2:3]).squeeze(1)
            sh, sp, sb = ix.sources(b[:, 0], b[:, 1], ix.E[b[:, 2]])
            err_src = max(err_src, float((sh + sp + sb - ref).abs().max()))
            err_fwd = max(err_fwd, float((ix.logits_all(b[:, 0], b[:, 1]).gather(1, b[:, 2:3]).squeeze(1) - ref).abs().max()))
        rng = np.random.default_rng(SEED)
        err_C = 0.0
        for i in rng.choice(len(T), 200, replace=False):
            h, r, t = (int(x) for x in T[i])
            C = ix.C(h, r, t)
            err_C = max(err_C, abs(float(C.sum() + ix.c1 @ ix.E[t]) - float(m.logits(T[i:i+1, 0], T[i:i+1, 1])[0, t])))
        EXACT_ERR.append(max(err_src, err_C))
        check("3 exact", f"{s} {k}: S_head+S_prior+S_bias = model logit on all {len(T)} test queries",
              err_src < 1e-4, f"max |err| = {err_src:.1e}")
        check("3 exact", f"{s} {k}: own BN-folded forward = model forward", err_fwd < 1e-4, f"max |err| = {err_fwd:.1e}")
        check("3 exact", f"{s} {k}: sum of full C tensor + S_bias = logit (200 queries)", err_C < 1e-4, f"max |err| = {err_C:.1e}")
check("3 exact", "largest error equals the value reported in the paper (\\numexactMaxErr)",
      max(EXACT_ERR) < 1e-4 and abs(max(EXACT_ERR) - macro_num("exactMaxErr")) <= 0.051 * macro_num("exactMaxErr"),
      f"recomputed {max(EXACT_ERR):.1e}, paper {MACROS['exactMaxErr']}")

# %% [markdown]
# ## 4. Prior support and centred source shares (Table II)
# For each model and each test query, with the mean-entity reference:
# * **Prior-supported:** `t` is still the filtered top-1 when only the head-independent terms
#   `S_prior + S_bias` are used. Ties count **against** `t` (pessimistic).
# * **Centred shares:** each source is linear in `e_t`, so `e_t` is replaced by `e_t − mean(E)`.
#   Then `share_x = |S_x| / (|S_head| + |S_prior| + |S_bias|)`, averaged over the top-1 predictions.
#
# These are compared with the saved arrays, then with Table II and the macros. The PS, Inv and
# Agree columns are restricted to top-1 predictions whose relation has at least one other head
# (head invariance is undefined otherwise), exactly as in the paper.

# %%
SRC = {}
with torch.no_grad():
    for (s, k), m in MODELS.items():
        d = [x for x, y in DATASETS if y == s][0]
        ix, true = IND[(s, k)], INDEP[d]["true"]
        T = torch.as_tensor(INDEP[d]["arr"]["test"], device=DEVICE)
        Ebar = ix.E.mean(0)
        agn, CH, CP, CB = [], [], [], []
        for s0 in range(0, len(T), 512):
            b = T[s0:s0 + 512]
            Wr = ix.Wr(b[:, 1])
            L0 = (torch.einsum("a,nab->nb", ix.p0, Wr) * ix.a1) @ ix.E.t() + (ix.E @ ix.c1)[None]
            for i, (h, r, t) in enumerate(b.tolist()):
                f = [x for x in true[(h, r)] if x != t]
                if f:
                    L0[i, f] = -float("inf")
            agn.append((L0 >= L0.gather(1, b[:, 2:3])).sum(1).cpu().numpy())
            for lst, x in zip((CH, CP, CB), ix.sources(b[:, 0], b[:, 1], ix.E[b[:, 2]] - Ebar)):
                lst.append(x.double().cpu().numpy())
        agn = np.concatenate(agn)
        CH, CP, CB = (np.concatenate(x) for x in (CH, CP, CB))
        SRC[(s, k)] = dict(agn=agn, CH=CH, CP=CP, CB=CB)
        z = np.load(f"results/sources/{s}_{k}_refent_raw.npz")
        top1 = RANKS[(s, k)] == 1
        check("4 sources", f"{s} {k}: filtered ranks = saved", np.array_equal(RANKS[(s, k)], z["ranks"]))
        agree_ps = np.mean((agn == 1)[top1] == (z["agnostic_rank"] == 1)[top1])
        check("4 sources", f"{s} {k}: prior-supported flags = saved", agree_ps >= 0.999, f"{100*agree_ps:.2f}% identical")
        tot = np.abs(CH) + np.abs(CP) + np.abs(CB)
        sh = {n: float(np.mean((np.abs(x) / tot)[top1])) for n, x in (("head", CH), ("prior", CP), ("bias", CB))}
        saved = jload(f"results/sources/{s}_{k}_refent.json")["rank1"]["centred"]
        check("4 sources", f"{s} {k}: centred shares = saved",
              all(close(sh[n], saved[f"share_{n}"], 1e-4) for n in sh),
              " ".join(f"{n}={100*v:.1f}%" for n, v in sh.items()))

# %% [markdown]
# ## 5. Head invariance (reference-free) and its agreement with prior support
# For each top-1 prediction `(h, r, t)`, 100 other heads `h'` of relation `r` are drawn from the
# training set. The score is the fraction of them for which `t` is still the filtered top answer
# (filtered by the true tails of the original `(h, r)`, ties against `t`).
#
# The random draws are **replayed exactly**: same NumPy generator, same seed, same query order.
# So each per-query value must match the saved one. The model's logits are recomputed for up to
# `N_INV` queries per model.

# %%
INV = {}
src_rows = table_rows("tab_sources")
row_i = 0
with torch.no_grad():
    for d, s in DATASETS:
        heads_of = defaultdict(set)
        for h, r, _ in INDEP[d]["arr"]["train"]:
            heads_of[int(r)].add(int(h))
        heads_of = {r: np.array(sorted(v)) for r, v in heads_of.items()}
        true = INDEP[d]["true"]
        test = INDEP[d]["arr"]["test"]
        for k in KINDS:
            m = MODELS[(s, k)]
            saved = np.load(f"results/invariance/{s}_{k}_per_query.npy")
            top1 = np.where(RANKS[(s, k)] == 1)[0]
            rng = np.random.default_rng(0)
            n_cmp = n_eq = 0
            for j, i in enumerate(top1):
                h, r, t = (int(x) for x in test[i])
                pool = heads_of[r][heads_of[r] != h]
                if len(pool) == 0:
                    continue
                hp = rng.choice(pool, size=min(100, len(pool)), replace=False)   # consumed for every query
                if n_cmp >= N_INV:
                    continue
                L = m.logits(torch.as_tensor(hp, device=DEVICE), torch.full((len(hp),), r, device=DEVICE))
                f = [x for x in true[(h, r)] if x != t]
                if f:
                    L[:, f] = -float("inf")
                v = float(((L >= L[:, t:t + 1]).sum(1) == 1).float().mean())
                n_cmp += 1
                n_eq += abs(v - saved[i]) < 1e-6
            check("5 invariance", f"{s} {k}: per-query invariance replayed = saved", n_eq >= 0.995 * n_cmp,
                  f"{n_eq}/{n_cmp} identical")
            # table II columns from recomputed prior support + saved invariance (all queries)
            v_all, ps_all = saved[top1], (SRC[(s, k)]["agn"] == 1)[top1]
            ok = ~np.isnan(v_all)
            v, ps = v_all[ok], ps_all[ok]
            g = dict(ps=ps.mean(), inv=np.mean(v > 0.5), inv_ps=v[ps].mean() if ps.any() else None,
                     inv_hr=v[~ps].mean() if (~ps).any() else None, agree=np.mean(ps == (v > 0.5)))
            INV[(s, k)] = g
            tab = src_rows[row_i][2:]
            row_i += 1
            mine = [g["ps"], g["inv"], g["inv_ps"], g["inv_hr"], g["agree"]]
            cmp = [(x, cell_num(c)) for x, c in zip(mine, tab[:5]) if x is not None and cell_num(c) is not None]
            sh = SRC[(s, k)]
            top = RANKS[(s, k)] == 1
            tot = np.abs(sh["CH"]) + np.abs(sh["CP"]) + np.abs(sh["CB"])
            shares = [np.mean((np.abs(sh[n]) / tot)[top]) for n in ("CH", "CP", "CB")]
            cmp += [(x, cell_num(c)) for x, c in zip(shares, tab[5:8]) if cell_num(c) is not None]
            check("5 invariance", f"{s} {k}: Table II row (PS, Inv, Inv|PS, Inv|HR, Agree, shares)",
                  all(close(100 * x, c, 0.5 + 1e-6) for x, c in cmp),
                  "recomputed " + ", ".join(f"{100*x:.0f}" for x, _ in cmp))

for d, s in DATASETS:
    X, g = s[:2], INV[(s, "tucker")]
    for key, val in (("PriorSupported", g["ps"]), ("InvMajority", g["inv"]), ("InvAgree", g["agree"])):
        check("5 invariance", f"macro \\num{X}{key}", close(100 * val, macro_num(X + key), 0.5 + 1e-6),
              f"recomputed {100*val:.1f}%, paper {MACROS[X + key]}")
ag = [g["agree"] for g in INV.values()]
check("5 invariance", "macros \\numagreeMin/\\numagreeMax (agreement range over the family)",
      close(100 * min(ag), macro_num("agreeMin"), 0.5 + 1e-6) and close(100 * max(ag), macro_num("agreeMax"), 0.5 + 1e-6),
      f"{100*min(ag):.0f}%–{100*max(ag):.0f}%")

# %% [markdown]
# ## 5b. The counting baseline, and how closely the isolated prior tracks the counts
# Tails are ranked by their training count with the relation, `n(., r, t)`, without any model.
# Recomputed here with separate code (dictionaries of counts, SciPy's Mann-Whitney U for the AUC):
# * the share of correct top-1 answers that are also the baseline's first choice;
# * the baseline's H@1 and MRR;
# * the AUC for predicting majority head invariance from the margin under counts and from the
#   margin under `S_prior + S_bias`, and the correlation of the two margins;
# * the share of all test queries for which the model's first new answer is the most frequent
#   remaining one;
# * per relation, how well the prior separates and orders the tails seen with that relation.

# %%
def auc_mw(x, y):
    return st.mannwhitneyu(x[y], x[~y]).statistic / (y.sum() * (~y).sum())


row_i = 0
PVC = defaultdict(list)
for d, s in DATASETS:
    arr, true, X = INDEP[d]["arr"], INDEP[d]["true"], s[:2]
    nE, nR = len(INDEP[d]["ents"]), len(INDEP[d]["rels"])
    N, seen_hr = defaultdict(lambda: defaultdict(int)), defaultdict(set)
    for h, r, t in arr["train"].tolist():
        N[r][t] += 1
        seen_hr[(h, r)].add(t)
    cnt = np.zeros((nR, nE))
    for r, dd in N.items():
        for t, c in dd.items():
            cnt[r, t] = c
    test = arr["test"]
    f_margin, f_rank = np.empty(len(test)), np.empty(len(test), int)
    for i, (h, r, t) in enumerate(test.tolist()):
        row = cnt[r].copy()
        row[list(true[(h, r)])] = -1                     # filtered: other true tails and t itself
        best = row.max()
        f_margin[i] = np.log1p(cnt[r, t]) - np.log1p(best)
        f_rank[i] = 1 + int((row >= cnt[r, t]).sum())    # ties against t
    for k in KINDS:
        m, ix = MODELS[(s, k)], IND[(s, k)]
        p_margin, is_mode = np.empty(len(test)), np.zeros(len(test), bool)
        with torch.no_grad():
            for s0 in range(0, len(test), 256):
                b = torch.as_tensor(test[s0:s0 + 256], device=DEVICE)
                L0 = ((torch.einsum("a,nab->nb", ix.p0, ix.Wr(b[:, 1])) * ix.a1) @ ix.E.t() + (ix.E @ ix.c1)[None]).cpu().numpy()
                L = m.logits(b[:, 0], b[:, 1]).cpu().numpy()
                for j, (h, r, t) in enumerate(b.tolist()):
                    own = L0[j, t]
                    L0[j, list(true[(h, r)])] = -np.inf
                    p_margin[s0 + j] = own - L0[j].max()
                    kn = list(seen_hr[(h, r)])
                    c = cnt[r].copy(); c[kn] = -1; L[j, kn] = -np.inf
                    is_mode[s0 + j] = c.max() > 0 and c[L[j].argmax()] == c.max()
            pv = defaultdict(list)
            for r in range(nR):
                sc = ((ix.p0 @ ix.Wr(torch.tensor([r], device=DEVICE))[0] * ix.a1) @ ix.E.t() + ix.E @ ix.c1).cpu().numpy()
                on, wt = cnt[r] > 0, int((test[:, 1] == r).sum())
                pv["seen_auc"].append((auc_mw(sc, on), wt)); pv["mode_first"].append((cnt[r][sc.argmax()] == cnt[r].max(), wt))
                if on.sum() >= 10 and len(set(cnt[r][on])) > 1:
                    pv["rho_seen"].append((st.spearmanr(sc[on], cnt[r][on])[0], wt))
        wm = {q: float(np.average([x for x, _ in z], weights=[w for _, w in z])) for q, z in pv.items()}
        PVC[s].append(wm)
        sp = jload(f"results/frequency/{s}_{k}_prior_vs_counts.json")
        check("5b counting", f"{s} {k}: prior vs counts per relation = saved",
              all(close(wm[q], sp[q]["query_weighted"], 1e-3) for q in wm), " ".join(f"{q}={v:.3f}" for q, v in wm.items()))
        saved = np.load(f"results/invariance/{s}_{k}_per_query.npy")
        top = RANKS[(s, k)] == 1
        ok = top & ~np.isnan(saved)
        y = saved[ok] > 0.5
        mine = dict(freq=np.mean(f_rank[top] == 1), rho=st.spearmanr(p_margin[top], f_margin[top])[0], mode=is_mode.mean())
        if y.any() and (~y).any():
            mine["auc_f"], mine["auc_p"] = auc_mw(f_margin[ok], y), auc_mw(p_margin[ok], y)
        sv = jload(f"results/frequency/{s}_{k}.json")
        ref = dict(freq=sv["top1"]["freq_top1"], rho=sv["top1"]["spearman_exact_vs_freq_margin"],
                   mode=sv["all_queries_train_filter"]["model_answer_is_most_frequent"],
                   auc_f=sv["top1"]["auc_invariance_freq_margin"], auc_p=sv["top1"]["auc_invariance_exact_margin"])
        check("5b counting", f"{s} {k}: counting-baseline statistics = saved", all(close(v, ref[q], 2e-3) for q, v in mine.items()),
              " ".join(f"{q}={v:.3f}" for q, v in mine.items()))
        tab = src_rows[row_i][10:13]
        row_i += 1
        cmp = [(100 * mine["freq"], cell_num(tab[0]), 0.5)] + [(mine[q], cell_num(c), 0.006) for q, c in (("auc_f", tab[1]), ("auc_p", tab[2])) if q in mine]
        check("5b counting", f"{s} {k}: Table II counting columns", all(c is None or close(v, c, tol + 1e-6) for v, c, tol in cmp), str(tab))
        if k == "tucker":
            per_rel = np.mean([np.mean((SRC[(s, k)]["agn"] == 1)[top & (test[:, 1] == r)]) for r in set(test[top][:, 1].tolist())])
            hr_f = np.mean(SRC[(s, k)]["agn"][top & (f_rank == 1)] != 1)
            n_r = np.bincount(test[top & (SRC[(s, k)]["agn"] == 1), 1], minlength=nR)
            if n_r.sum():
                check("5b counting", f"{s}: share of prior-supported answers in the five largest relations",
                      close(100 * np.sort(n_r)[-5:].sum() / n_r.sum(), macro_num(X + "PSTopFive"), 0.5 + 1e-6)
                      and (n_r > 0).sum() == macro_num(X + "PSnRel"), f"{100 * np.sort(n_r)[-5:].sum() / n_r.sum():.1f}% in 5 of {(n_r > 0).sum()}")
            if s == "codexm":          # Wikidata ids of the five relations named in the text
                named = {"P27": "citizenship", "P1412": "language", "P106": "occupation", "P1303": "instrument", "P495": "country of origin"}
                got = {INDEP[d]["rels"][r] for r in np.argsort(n_r)[-5:]}
                check("5b counting", "codexm: the five relations named in the text", got == set(named), str(sorted(got)))
            for key, val, tol in (("FreqTop", 100 * mine["freq"], 0.5), ("ModeAll", 100 * mine["mode"], 0.5), ("FreqHone", np.mean(f_rank == 1), 5e-4),
                                  ("PSperRel", 100 * per_rel, 0.5), ("FreqButHR", 100 * hr_f, 0.5)):
                check("5b counting", f"macro \\num{X}{key}", close(val, macro_num(X + key), tol + 1e-6), f"recomputed {val:.3f}, paper {MACROS[X + key]}")
    for key, tag in (("seen_auc", "SeenAucTucker"), ("rho_seen", "SeenRhoTucker")):
        check("5b counting", f"macro \\num{X}{tag}", close(PVC[s][0][key], macro_num(X + tag), 0.005 + 1e-6), f"{PVC[s][0][key]:.3f}")
    ps_, inv_ = [], []
    for k in KINDS:                # as in Table II: predictions for which head invariance is defined
        v = np.load(f"results/invariance/{s}_{k}_per_query.npy")
        ok = (RANKS[(s, k)] == 1) & ~np.isnan(v)
        ps_.append(100 * np.mean(SRC[(s, k)]["agn"][ok] == 1)); inv_.append(100 * np.mean(v[ok] > 0.5))
    check("5b counting", f"macros \\num{X}PSMin/Max and InvMajMin/Max", all(close(f_(v), macro_num(X + t_ + b_), 0.5 + 1e-6)
          for v, t_ in ((ps_, "PS"), (inv_, "InvMaj")) for f_, b_ in ((min, "Min"), (max, "Max"))), f"PS {min(ps_):.0f}–{max(ps_):.0f}%, Inv. {min(inv_):.0f}–{max(inv_):.0f}%")
    for key, tag, f in (("seen_auc", "SeenAuc", 1), ("rho_seen", "SeenRho", 1), ("mode_first", "PriorMode", 100)):
        v = [x[key] * f for x in PVC[s]]
        check("5b counting", f"macros \\num{X}{tag}Min/Max", all(close(a_, macro_num(X + tag + b_), (0.5 if f == 100 else 0.005) + 1e-6)
              for a_, b_ in ((min(v), "Min"), (max(v), "Max"))), f"{min(v):.2f}–{max(v):.2f}")

# %% [markdown]
# ## 6. Integrated Gradients and Grad×Input reduce to the exact attribution (Sect. III)
# The logit is linear in the core `G`, which gives three facts:
# * **Grad×Input on the logit** equals `C` exactly.
# * **Grad×Input on the probability** is `σ'(logit)·C`, a positive multiple of `C`.
# * **IG on the probability** from `G = 0` is `C·(σ(L)−σ(S_bias))/(L−S_bias)`, again a positive
#   multiple of `C`.
#
# The checks below use autograd, with IG integrated by a 64-step midpoint rule. Because every
# variant is a positive multiple of `C`, each selects the same top-1000 entries as `C`.

# %%
for d, s in DATASETS:
    m, ix = MODELS[(s, "tucker")], IND[(s, "tucker")]
    test = INDEP[d]["arr"]["test"]
    qs = np.where(RANKS[(s, "tucker")] == 1)[0][:N_GRAD]
    worst_gxi = worst_ig = 0.0
    same = 1000
    for i in qs:
        h, r, t = (int(x) for x in test[i])
        hb, rb = torch.tensor([h], device=DEVICE), torch.tensor([r], device=DEVICE)
        C = ix.C(h, r, t).flatten()
        W = ix.G.clone().requires_grad_(True)
        L = m.logits(hb, rb, W)[0, t]
        (g,) = torch.autograd.grad(L, W)
        worst_gxi = max(worst_gxi, float(((g * ix.G).flatten() - C).norm() / C.norm()))
        tot = torch.zeros_like(ix.G)
        for st_ in range(64):
            Wa = ((st_ + 0.5) / 64 * ix.G).clone().requires_grad_(True)
            P = torch.sigmoid(m.logits(hb, rb, Wa)[0, t])
            tot += torch.autograd.grad(P, Wa)[0]
        ig = (ix.G * tot / 64).flatten()
        cos = float(torch.nn.functional.cosine_similarity(ig, C, dim=0))
        worst_ig = max(worst_ig, 1 - cos)
        same = min(same, len(set(torch.topk(ig, 1000).indices.tolist()) & set(torch.topk(C, 1000).indices.tolist())))
    check("6 gradients", f"{s}: Grad×Input(logit) = C ({len(qs)} queries)", worst_gxi < 1e-4, f"max rel. err {worst_gxi:.1e}")
    check("6 gradients", f"{s}: IG(prob) is a positive multiple of C", worst_ig < 1e-4, f"min cosine {1-worst_ig:.6f}")
    check("6 gradients", f"{s}: IG selects the same top-1000 entries as C (up to float noise at the cut-off)",
          same >= 998, f"smallest overlap {same}/1000")

# %% [markdown]
# ## 7. Dimension-level deletion (Table III)
# For a query `(h, r, t)` that the model ranks first:
# 1. Score every core entry `(p, a, b)` with each method.
# 2. Zero the `k` highest-scoring entries in a copy `W'` of the core.
# 3. Recompute all logits through the model's own forward pass, `model.logits(h, r, W=W')`.
# 4. Check whether `t` is still the filtered top-1.
#
# The library applied the deletion with an analytic shortcut. This cell uses a brute-force copy of
# the core instead, so it checks that shortcut as well. The foil is the best filtered tail other
# than `t`. The aggregate flip rates are then recounted from all saved per-query records and
# compared with Table III and the macros.

# %%
K_GRID = [10, 100, 1000, 10000, 100000]
DIM_METHODS = ["contrastive", "exact", "exact_abs", "Wr_mag", "W_mag", "legacy_abs"]


def dim_scores(method, ix, h, r, t, foil):
    G, w = ix.G, ix.R[r]
    if method == "contrastive":
        return ix.C(h, r, t, foil).flatten()
    if method == "exact":
        return ix.C(h, r, t).flatten()
    if method == "exact_abs":
        return ix.C(h, r, t).abs().flatten()
    if method == "Wr_mag":
        return (w[:, None, None] * G).abs().flatten()
    if method == "W_mag":
        return G.abs().flatten()
    if method == "legacy_abs":   # the legacy notebooks: (d_e, d_r, d_e) reshape of the stored core, raw embeddings, no BN
        Wl = G.reshape(G.shape[1], G.shape[0], G.shape[2])
        return torch.einsum("ijk,i,j,k->ijk", Wl, ix.E[h], w, ix.E[t]).abs().flatten()
    raise ValueError(method)


dim_rows = table_rows("tab_dims")
for col, (d, s) in enumerate(DATASETS):
    m, ix, true = MODELS[(s, "tucker")], IND[(s, "tucker")], INDEP[d]["true"]
    recs = [json.loads(l) for l in open(f"results/dim/{s}_tucker/records.jsonl")]
    rng = np.random.default_rng(SEED)
    match = total = 0
    with torch.no_grad():
        for q in rng.choice(len(recs), min(N_DIM, len(recs)), replace=False):
            rec = recs[q]
            h, r, t = rec["h"], rec["r"], rec["t"]
            hb, rb = torch.tensor([h], device=DEVICE), torch.tensor([r], device=DEVICE)
            L = m.logits(hb, rb)[0].clone()
            filt = [x for x in true[(h, r)] if x != t]
            Lf = L.clone(); Lf[filt] = -float("inf"); Lf[t] = -float("inf")
            foil = int(torch.argmax(Lf))
            if foil != rec["foil"]:
                total += 1
                continue
            for meth in DIM_METHODS:
                idx = torch.topk(dim_scores(meth, ix, h, r, t, foil), max(K_GRID)).indices
                for j, kk in enumerate(K_GRID):
                    W2 = ix.G.clone()
                    W2.view(-1)[idx[:kk]] = 0.0
                    Lk = m.logits(hb, rb, W2)
                    rk = int(filtered_rank_rows(Lk, torch.tensor([t], device=DEVICE), [true[(h, r)]])[0])
                    total += 1
                    match += (rk == 1) == (rec["core"][meth]["rank"][j] == 1)
    check("7 deletion", f"{s}: brute-force ablation reproduces saved rank-1 outcome", match >= 0.995 * total,
          f"{match}/{total} (query, method, k) outcomes identical")
    # aggregate flip rates from all saved records
    S = jload(f"results/dim/{s}_tucker/summary.json")
    ks = S["core"]["k"]
    for meth in ["contrastive", "exact", "exact_abs", "Wr_mag", "W_mag", "legacy_abs", "random"]:
        fr = [np.mean([rc["core"][meth]["rank"][j] > 1 for rc in recs]) for j in range(len(ks))]
        ok = all(close(a, b, 1e-9) for a, b in zip(fr, S["core"]["methods"][meth]["flip_rate"]))
        mk = f"{s[:2]}Dim{meth.replace('_', '')}Thou"
        ok_m = close(100 * fr[ks.index(1000)], macro_num(mk), 0.05 + 1e-6)
        check("7 deletion", f"{s} {meth}: flip rates recounted from {len(recs)} records = summary and \\num{mk}",
              ok and ok_m, f"@1e3 {100*fr[ks.index(1000)]:.1f}%, @1e4 {100*fr[ks.index(10000)]:.1f}%")
    for gm in ("grad_x_input", "ig"):     # the paper's claim, per method
        same = np.mean([rc["same_set_as_exact"][gm] for rc in recs])
        check("7 deletion", f"{s}: {gm} selects the same entries as C on >99.8% of queries", same > 0.998, f"{100*same:.2f}%")
# Table III cells (fraction at 1e3 and 1e4) for the methods with a row
label_of = {"Exact contrastive (ours)": "contrastive", "Exact $C$ (ours)": "exact", "Exact $|C|$": "exact_abs",
            "$|w_r\\G|$ magnitude": "Wr_mag", "$|\\G|$ magnitude": "W_mag", "Legacy (axis-swapped) $|C|$": "legacy_abs",
            "Random": "random"}
for row in dim_rows:
    meth = label_of.get(row[0])
    if not meth:
        continue
    for col, (d, s) in enumerate(DATASETS2):
        S = jload(f"results/dim/{s}_tucker/summary.json")
        ks = S["core"]["k"]
        for jj, kk in enumerate((1000, 10000)):
            v = S["core"]["methods"][meth]["flip_rate"][ks.index(kk)]
            c = cell_num(row[1 + 3 * col + jj])
            if not close(v, c, 5e-4 + 1e-9):
                check("7 deletion", f"Table III {row[0]} {s} @{kk}", False, f"{v:.3f} vs {c}")
check("7 deletion", "Table III cells (@1e3, @1e4) all match the summaries", not any(
    r[2] == "FAIL" and r[1].startswith("Table III") for r in RESULTS))

# %% [markdown]
# ## 8. Fact-level necessity by full retraining (Table IV)
# The retraining runs took about 6 h per dataset. This section verifies what they rest on:
# 1. **Prediction selection.** All 100 explained predictions are filtered rank 1 under `M0`.
# 2. **Explanation validity.** Every explanation fact is a real training fact about the head `h`.
#    The number of removed facts matches what each retrain recorded.
# 3. **Counts.** Flips are recounted from the saved post-retrain ranks.
# 4. **Significance.** The exact McNemar test against Random and the Holm correction are
#    re-implemented with `scipy.stats.binomtest`. This gives the † marks.
# 5. **Prior support.** Per prediction, it is recomputed under `M0` with the mean-entity
#    reference, giving the stratified counts. They are **not** evidence for the prior-support
#    label on their own: prior-supported predictions also have larger margins. The margins and the
#    margin-matched comparison are therefore recomputed too.
# 6. **Mirror facts.** On WN18RR, the count of top facts that are the reversed predicted triple
#    is recomputed.
#
# With `RUN_RETRAIN = True`, one configuration is retrained end to end. Its ranks must equal the
# saved ones bit for bit, because training is deterministic.

# %%
METHODS = ["DAR-cos", "Kelpie", "CRIAGE", "TracIn", "GradCos"]
TABLE_NAME = {"DAR-cos": "DAR (ours)", "Kelpie": "Kelpie (re-impl.)", "CRIAGE": "CRIAGE (head side)",
              "TracIn": "TracIn ($\\ehv$)", "GradCos": "Gradient cosine", "Random": "Random (noise floor)"}
facts_tab = {r[0]: r for r in table_rows("tab_facts")}


def holm_indep(p):
    p = np.asarray(p, float); m = len(p); out = np.empty(m); run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (m - rank) * p[i]); out[i] = min(1.0, run)
    return out


def inverse_rel(rels, r):
    n = rels[r]
    return rels.index(n[:-8] if n.endswith("_reverse") else n + "_reverse")


NEC = {}
for col, (d, s) in enumerate(DATASETS2):
    D = f"results/necessity/{s}"
    kg, tr = KG[d], INDEP[d]["arr"]["train"]
    preds = jload(f"{D}/predictions.json")["predictions"]
    P = np.array([[p["h"], p["r"], p["t"]] for p in preds])
    m0 = load_checkpoint(f"checkpoints/{s}_tucker_ret_e200.pth", kg, "tucker", device=DEVICE).eval()
    r0 = all_ranks(m0, d, P)
    check("8 necessity", f"{s}: all {len(P)} explained predictions are rank 1 under M0", bool((r0 == 1).all()))
    key = {(int(h), int(r), int(t)): i for i, (h, r, t) in enumerate(tr)}
    check("8 necessity", f"{s}: no explained prediction is itself a training fact",
          not any((int(h), int(r), int(t)) in key for h, r, t in P))
    pair = {i: key[(int(t), inverse_rel(INDEP[d]["rels"], int(r)), int(h))] for i, (h, r, t) in enumerate(tr)}
    EXPL = {}
    for meth in METHODS + ["Random"]:
        E = jload(f"{D}/expl_{meth}.json")["explanations"]
        EXPL[meth] = E
        ok = len(E) == len(P)
        for e, (h, r, t) in zip(E, P):
            for row, fact in zip(e["rows"], e["facts"]):
                hh, rr, tt = tr[row]
                ok &= hh == h and [INDEP[d]["ents"][hh], INDEP[d]["rels"][rr], INDEP[d]["ents"][tt]] == list(fact)
        check("8 necessity", f"{s} {meth}: every explanation fact is a training fact about the head", bool(ok))
    flips, ranks = {}, {}
    for meth in METHODS + ["Random"]:
        for k in (1, 3):
            f = jload(f"{D}/retrain_{meth}_k{k}.json")
            removed = sorted({x for e in EXPL[meth] for x in e["rows"][:k]})
            expanded = sorted(set(removed) | {pair[x] for x in removed})
            ok_n = f["n_removed_facts"] == len(removed)
            ranks[(meth, k)] = np.array(f["ranks"])
            flips[(meth, k)] = int((ranks[(meth, k)] > 1).sum())
            check("8 necessity", f"{s} {meth} k={k}: removed {len(removed)} facts ({len(expanded)} rows incl. reverses) as recorded",
                  ok_n, f"{flips[(meth, k)]} flips")
    for c in ("control", "control_s1"):
        flips[c] = int((np.array(jload(f"{D}/retrain_{c}_k0.json")["ranks"]) > 1).sum())
    # significance vs Random, Holm over the five methods, per (dataset, k)
    for k in (1, 3):
        ref = ranks[("Random", k)] > 1
        pv = []
        for meth in METHODS:
            a = ranks[(meth, k)] > 1
            n01, n10 = int(np.sum(~ref & a)), int(np.sum(ref & ~a))
            pv.append(1.0 if n01 + n10 == 0 else st.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
        adj = holm_indep(pv)
        for meth, pa in zip(METHODS, adj):
            dag = pa < 0.05 and flips[(meth, k)] > flips[("Random", k)]
            cell = facts_tab[TABLE_NAME[meth]][1 + 2 * col + (k == 3)]
            check("8 necessity", f"{s} k={k} {meth}: Table IV cell = {flips[(meth, k)]}{'†' if dag else ''}",
                  cell_num(cell) == flips[(meth, k)] and (("dagger" in cell) == dag), f"Holm p = {pa:.3g}; table '{cell}'")
        cell = facts_tab["Random (noise floor)"][1 + 2 * col + (k == 3)]
        check("8 necessity", f"{s} k={k} Random: Table IV cell", cell_num(cell) == flips[("Random", k)], f"{flips[('Random', k)]}")
    X = s[:2]
    check("8 necessity", f"{s}: same-seed control flips (\\num{X}FlipsSame)", flips["control"] == macro_num(X + "FlipsSame"), f"{flips['control']}")
    check("8 necessity", f"{s}: other-seed control flips (\\num{X}FlipsSeed)", flips["control_s1"] == macro_num(X + "FlipsSeed"), f"{flips['control_s1']}")
    # prior support of each explained prediction under M0 (mean-entity reference, pessimistic ties)
    ix0, true = Indep(m0), INDEP[d]["true"]
    with torch.no_grad():
        Pt = torch.as_tensor(P, device=DEVICE)
        L0 = (torch.einsum("a,nab->nb", ix0.p0, ix0.Wr(Pt[:, 1])) * ix0.a1) @ ix0.E.t() + (ix0.E @ ix0.c1)[None]
        for i, (h, r, t) in enumerate(P.tolist()):
            f_ = [x for x in true[(h, r)] if x != t]
            if f_:
                L0[i, f_] = -float("inf")
        ps = ((L0 >= L0.gather(1, Pt[:, 2:3])).sum(1) == 1).cpu().numpy()
    saved_ps = np.array(jload(f"{D}/summary.json")["per_prediction"]["prior_supported"], bool)
    check("8 necessity", f"{s}: per-prediction prior support = saved", np.array_equal(ps, saved_ps), f"{ps.sum()} prior-supported")
    if f"{X}StratPS" in MACROS:
        check("8 necessity", f"{s}: \\num{X}StratPS / \\num{X}StratHR", ps.sum() == macro_num(X + "StratPS") and (~ps).sum() == macro_num(X + "StratHR"))
        for meth, tag in (("DAR-cos", "DAR"), ("Kelpie", "Kelpie"), ("Random", "Random")):
            fl = ranks[(meth, 1)] > 1
            check("8 necessity", f"{s} {meth} k=1: flips among prior-supported / head-reliant",
                  fl[ps].sum() == macro_num(f"{X}Strat{tag}PS") and fl[~ps].sum() == macro_num(f"{X}Strat{tag}HR"),
                  f"{fl[ps].sum()}/{ps.sum()} vs {fl[~ps].sum()}/{(~ps).sum()}")
    same_top = sum(a["rows"][0] == b["rows"][0] for a, b in zip(EXPL["DAR-cos"], EXPL["GradCos"]))
    check("8 necessity", f"{s}: DAR and gradient cosine share the top fact (\\num{X}SameTopDARGradCos)", same_top == macro_num(X + "SameTopDARGradCos"), f"{same_top}/100")
    if s == "fb15k237":
        from scipy.optimize import linear_sum_assignment
        with torch.no_grad():
            Lm = m0.logits(Pt[:, 0], Pt[:, 1]).cpu().numpy()
        mg = np.empty(len(P))
        for i, (h, r, t) in enumerate(P.tolist()):
            own = Lm[i, t]; Lm[i, list(true[(h, r)])] = -np.inf; mg[i] = own - Lm[i].max()
        I, J = np.flatnonzero(ps), np.flatnonzero(~ps)
        gap = np.abs(np.subtract.outer(mg[I], mg[J]))
        a_, b_ = linear_sum_assignment(np.where(gap <= 0.5, gap, 1e3))
        keep = gap[a_, b_] <= 0.5
        check("8 necessity", "margins of prior-supported / head-reliant predictions", close(np.median(mg[I]), macro_num("fbMarginPS"), 0.051)
              and close(np.median(mg[J]), macro_num("fbMarginHR"), 0.051), f"median {np.median(mg[I]):.2f} vs {np.median(mg[J]):.2f}")
        check("8 necessity", "margin-matched pairs", keep.sum() == macro_num("fbMatchedPairs"), f"{keep.sum()}")
        for meth, tag in (("DAR-cos", "DAR"), ("Kelpie", "Kelpie"), ("Random", "Random")):
            fl = ranks[(meth, 1)] > 1
            x_, y_ = fl[I[a_[keep]]].sum(), fl[J[b_[keep]]].sum()
            check("8 necessity", f"margin-matched flips, {tag} k=1", x_ == macro_num(f"fbMatched{tag}PS") and y_ == macro_num(f"fbMatched{tag}HR"), f"{x_} vs {y_}")
    # mirror facts: top-1 fact connects the same (h, t) pair as the prediction
    mir = {meth: [bool(e["rows"]) and tr[e["rows"][0]][0] == h and tr[e["rows"][0]][2] == t for e, (h, r, t) in zip(EXPL[meth], P)]
           for meth in METHODS + ["Random"]}
    cnt = [sum(mir[x]) for x in METHODS]
    if f"{X}MirrorMin" in MACROS:
        check("8 necessity", f"{s}: mirror-fact counts (\\num{X}MirrorMin..Max, Random)",
              min(cnt) == macro_num(X + "MirrorMin") and max(cnt) == macro_num(X + "MirrorMax") and sum(mir["Random"]) == macro_num(X + "MirrorRandom"),
              f"methods {min(cnt)}–{max(cnt)}, Random {sum(mir['Random'])}")
    NEC[s] = dict(P=P, EXPL=EXPL, ranks=ranks, pair=pair)
    del m0
    torch.cuda.empty_cache()

# %%
if RUN_RETRAIN:
    from xtucker.lp import train   # the training procedure under test
    d = dict((y, x) for x, y in DATASETS)[RETRAIN_DATASET]
    s = RETRAIN_DATASET
    kg, tr = KG[d], INDEP[d]["arr"]["train"]
    nec = NEC[s]
    removed = sorted({x for e in nec["EXPL"][RETRAIN_METHOD] for x in e["rows"][:RETRAIN_K]})
    drop = np.zeros(len(tr), bool)
    drop[removed] = True
    drop[[nec["pair"][x] for x in removed]] = True
    t0 = time.time()
    model = train(kg, "tucker", train_triples=tr[~drop], seed=0, epochs=200, device=DEVICE, log=lambda *_: None)
    new = all_ranks(model.eval(), d, nec["P"])
    old = nec["ranks"][(RETRAIN_METHOD, RETRAIN_K)]
    check("8 retrain", f"{s} {RETRAIN_METHOD} k={RETRAIN_K}: full retrain reproduces saved ranks exactly",
          np.array_equal(new, old), f"{int((new > 1).sum())} flips, {(time.time()-t0)/60:.0f} min")
else:
    print("RUN_RETRAIN = False: skipped (set it to True to re-run one retrain end to end).")

# %% [markdown]
# ## 9. Worked examples in the text (Sect. V)
# These are the numbers quoted for the two FB15k-237 cards, recomputed with the mean-entity
# reference:
# * the probability;
# * the centred shares;
# * whether the prediction is prior-supported, or the rank the answer drops to without the head;
# * DAR's top supporting facts, taken from the saved card file.

# %%
d, s = "FB15k-237", "fb15k237"
names = {}
for l in open(f"data/{d}/entity2text.txt", encoding="utf-8"):
    k_, v_ = l.rstrip("\n").split("\t", 1)
    names[k_] = v_.split(",")[0].strip()
byname = {v: k for k, v in names.items()}
m, ix, true = MODELS[(s, "tucker")], IND[(s, "tucker")], INDEP[d]["true"]
ents, rels = INDEP[d]["ents"], INDEP[d]["rels"]


def card(head, rel_sub, tail):
    h, t = ents.index(byname[head]), ents.index(byname[tail])
    r = next(i for i, x in enumerate(rels) if rel_sub(x) and t in true[(h, i)])
    with torch.no_grad():
        L = ix.logits_all(torch.tensor([h], device=DEVICE), torch.tensor([r], device=DEVICE))[0]
        cen = [float(x[0]) for x in ix.sources(torch.tensor([h], device=DEVICE), torch.tensor([r], device=DEVICE),
                                              (ix.E[t] - ix.E.mean(0))[None])]
        tot = sum(abs(x) for x in cen)
        L0 = (ix.p0 @ ix.Wr(torch.tensor([r], device=DEVICE))[0] * ix.a1) @ ix.E.t() + ix.E @ ix.c1
        f_ = [x for x in true[(h, r)] if x != t]
        L0[f_] = -float("inf")
    return dict(p=float(torch.sigmoid(L[t])), head=100 * abs(cen[0]) / tot, prior=100 * abs(cen[1]) / tot,
                offset=100 * abs(cen[2]) / tot, agn_rank=int((L0 >= L0[t]).sum()), h=h, r=r, t=t)


c1 = card("Rocky V", lambda x: x.endswith("/film/film/language"), "English Language")
check("9 examples", "Rocky V → English Language: p=0.66, 57% prior / 16% offset / 27% head, still first without the head",
      round(c1["p"], 2) == 0.66 and round(c1["prior"]) == 57 and round(c1["offset"]) == 16 and round(c1["head"]) == 27
      and c1["agn_rank"] == 1, str({k: round(v, 2) for k, v in c1.items()}))
_tr = INDEP[d]["arr"]["train"]
_n = np.bincount(_tr[_tr[:, 1] == c1["r"], 2], minlength=len(ents))
_n[[x for x in true[(c1["h"], c1["r"])] if x != c1["t"]]] = -1
check("9 examples", "English Language is the most frequent answer of the relation, with 1,477 training facts",
      int(_n[c1["t"]]) == 1477 and int((_n >= _n[c1["t"]]).sum()) == 1, f"n = {int(_n[c1['t']])}")
c2 = card("Daniel Inouye", lambda x: "legislative_sessions" in x and not x.endswith("_reverse"), "95th United States Congress")
check("9 examples", "Daniel Inouye → 95th Congress: p=0.64, 81% head, rank 14 without the head",
      round(c2["p"], 2) == 0.64 and round(c2["head"]) == 81 and c2["agn_rank"] == 14, str({k: round(v, 2) for k, v in c2.items()}))
txt = open("results/case_studies/fb15k237.md", encoding="utf-8").read()
check("9 examples", "Inouye card lists the 96th, 94th and 98th Congress sessions as DAR's top facts",
      "(Daniel Inouye, legislative sessions, 96th United States Congress); (Daniel Inouye, legislative sessions, 94th United States Congress); "
      "(Daniel Inouye, legislative sessions, 98th United States Congress)" in txt)

# %% [markdown]
# ## Summary

# %%
import pandas as pd

df = pd.DataFrame(RESULTS, columns=["section", "check", "status", "detail"])
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_rows", 500)
print(df.groupby("section")["status"].value_counts().unstack(fill_value=0))
n_fail = int((df.status == "FAIL").sum())
print(f"\n{len(df)} checks, {len(df) - n_fail} PASS, {n_fail} FAIL   ({(time.time()-T0)/60:.1f} min)")
if n_fail:
    display(df[df.status == "FAIL"])
else:
    print("All paper results verified.")
