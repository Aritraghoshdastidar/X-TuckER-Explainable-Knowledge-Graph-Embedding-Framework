# %% [markdown]
# # X-TuckER v2 — the whole project in one notebook
#
# **Exact explanations for Tucker-family knowledge-graph embeddings: from raw data to every number in the paper.**
#
# This notebook is the single entry point to the project. Run it top to bottom and it:
#
# 1. downloads the three benchmark datasets and checks that they are byte-identical to the ones used;
# 2. trains the nine models analysed in the paper, plus the two reference models for the retraining study;
# 3. shows **the method itself** on a real prediction: the exact decomposition, written out in a few lines of PyTorch;
# 4. runs every experiment, displaying its result as it finishes, with what to expect and why:
#    * exactness and link prediction;
#    * where the evidence comes from;
#    * head invariance;
#    * the counting baseline: do the models reproduce relation-answer frequencies?
#    * dimension-level deletion;
#    * explanation cards;
#    * training-fact explanations checked by full retraining;
# 5. writes the paper's tables, number macros and figures;
# 6. runs the unit tests and the independent verification notebook, which re-derives every paper
#    number with separate code: 320 checks, PASS/FAIL each.
#
# ### How long it takes, and how to run it
# Times are for one NVIDIA RTX 4050 Laptop GPU.
#
# | Part | Time |
# |---|---|
# | Data | 1 min |
# | Training the 11 models | ≈ 12 h |
# | Analyses | ≈ 1 h |
# | Retraining study (28 retrains) | ≈ 21 h |
# | Paper and verification | ≈ 40 min |
#
# The notebook is **resumable**:
# * every step writes its result to `results/` or `checkpoints/`, and is skipped when that file
#   already exists;
# * after an interruption, run all cells again and it continues where it stopped;
# * with the released checkpoints and results in place, the whole notebook re-runs in about
#   40 minutes and only re-checks and re-displays everything.
#
# To recompute **everything** from scratch, set `FORCE_ALL = True`. To recompute selected stages,
# put their names in `FORCE`.
#
# For long runs, executing the notebook headless is more robust than a browser tab:
# ```
# python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/reproduce_all.ipynb
# ```
#
# ### Running on Google Colab
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/blob/main/notebooks/reproduce_all.ipynb)
#
# Use *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The first code cell detects
# Colab and then:
# * mounts Google Drive, so results survive a disconnect (set `USE_GOOGLE_DRIVE = False` to skip);
# * clones this repository into `MyDrive/X-TuckER`, or updates it;
# * installs the requirements;
# * downloads the trained checkpoints (≈ 400 MB) from the GitHub release `v2.0` and checks their
#   SHA-256.
#
# Because the results are also in the repository, **every training and experiment step is then
# skipped**. The notebook re-displays all results and re-verifies every claim (about an hour on a T4).
#
# To recompute from scratch on Colab, set `DOWNLOAD_RELEASED_CHECKPOINTS = False` or set `FORCE`.
# Expect ≈ 1.5–2× the times above. Free Colab sessions end after a few hours, so a full run needs
# several sessions; it resumes from Drive each time.
#
# ### Where the code lives
# The method is implemented in the tested package `xtucker/`, and each experiment is a script in
# `scripts/`. This notebook calls those scripts, so it produces exactly the files the paper was
# built from. §3 re-implements the core decomposition inline, so you can see the method without
# reading the package. `REPRODUCE.md` maps every claim to its script, output file and LaTeX macro.

# %% [markdown]
# ## 0. Settings

# %%
FORCE_ALL = False            # True: recompute every step even if its output exists (≈ 34 h)
FORCE = set()                # or recompute selected stages, e.g. {"analyses", "dims"}
INSTALL_REQUIREMENTS = False # True: pip install -r requirements.txt first
RUN_VERIFICATION = True      # run the unit tests and notebooks/verify_results.ipynb at the end
SHOW_EVERY_LINE = False      # True: echo every line the scripts print (long); False: progress lines only

# Released artefacts (used when a checkpoint is missing) and Colab behaviour
DOWNLOAD_RELEASED_CHECKPOINTS = True   # fetch trained models from the GitHub release instead of training them
REPO = "Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework"
RELEASE_TAG = "v2.0"
USE_GOOGLE_DRIVE = True      # Colab only: keep the repository (and all outputs) on Google Drive

# %%
import hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Colab starts in /content with nothing checked out: get the repository (persistently, if Drive is used)
    base = Path("/content")
    if USE_GOOGLE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        base = Path("/content/drive/MyDrive")
    ROOT = base / "X-TuckER"
    if not (ROOT / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", str(ROOT)], check=True)
    else:
        subprocess.run(["git", "-C", str(ROOT), "pull", "--ff-only"], check=False)
    INSTALL_REQUIREMENTS = True
else:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
LOGS = ROOT / "results" / "notebook_logs"
LOGS.mkdir(parents=True, exist_ok=True)

if INSTALL_REQUIREMENTS:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "nbconvert", "pytest"], check=True)

import numpy as np
import pandas as pd
import torch
from IPython.display import Image, Markdown, display

print("repository :", ROOT)
print("python     :", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda)
print("GPU        :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none — training would take days on CPU")

DATASETS = [("FB15k-237", "fb15k237"), ("WN18RR", "wn18rr"), ("CoDEx-M", "codexm")]
DATASETS2 = DATASETS[:2]      # explanation cards and the retraining study do not include CoDEx-M
KINDS = ["tucker", "distmult", "complex"]
STEP_LOG = []


def step(stage, name, outputs, cmd):
    """Run one pipeline step unless all its outputs exist (resumable). Steps without outputs always run.

    The script's full output goes to results/notebook_logs/<name>.log; progress lines are shown here."""
    outputs = [outputs] if isinstance(outputs, (str, Path)) else outputs
    if outputs and not (FORCE_ALL or stage in FORCE) and all(Path(o).exists() for o in outputs):
        print(f"✓ {name}: already done ({outputs[0]})")
        STEP_LOG.append((stage, name, "skipped (exists)", 0.0))
        return
    print(f"▶ {name}\n  $ {' '.join(map(str, cmd))}")
    t0 = time.time()
    log = open(LOGS / f"{name}.log", "w", encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable] + [str(c) for c in cmd], cwd=ROOT, env=env, text=True,
                         encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = []
    for line in p.stdout:
        log.write(line); log.flush()
        tail = (tail + [line.rstrip()])[-8:]
        if SHOW_EVERY_LINE or re.search(r"epoch \d+/\d+|done|retrain |selected|valid|test|^\s*\d+/\d+ ", line):
            print("   ", line.rstrip()[:160])
    rc = p.wait()
    log.close()
    dt = time.time() - t0
    STEP_LOG.append((stage, name, "ran" if rc == 0 else f"FAILED ({rc})", dt))
    if rc != 0:
        print("\n".join(tail))
        raise RuntimeError(f"{name} failed (exit {rc}); full log: {LOGS / (name + '.log')}")
    print(f"  finished in {dt/60:.1f} min")


def jload(p):
    return json.load(open(p, encoding="utf-8"))

# %% [markdown]
# ## 1. Data
# The paper uses three link-prediction benchmarks from different sources. The first two had their
# inverse-relation test leakage removed by their authors.
# * **FB15k-237** (Toutanova & Chen, 2015): 14,541 Freebase entities, 237 relations, 272k training facts.
# * **WN18RR** (Dettmers et al., 2018): 40,943 WordNet synsets, 11 relations, 87k training facts.
#
# * **CoDEx-M** (Safavi & Koutra, 2020): 17,050 Wikidata entities, 51 relations, 186k training facts.
#   It tests whether the main finding extends beyond FB15k-237.
#
# FB15k-237 and WN18RR splits come from the original TuckER repository, CoDEx-M from its authors. Entity names come from the KG-BERT release and
# are used only to print readable explanation cards. Each prediction task is `(head, relation, ?)`.
# As in TuckER, every triple is also added in reverse, `(tail, relation_reverse, head)`, so
# predicting heads becomes predicting tails.
#
# The SHA-256 checksums in `checksums.sha256` pin the exact bytes, so a later change to the
# upstream files would be detected.

# %%
URLS = {"split": "https://raw.githubusercontent.com/ibalazevic/TuckER/master/data/{d}/{s}.txt",
        "codex": "https://raw.githubusercontent.com/tsafavi/codex/master/data/triples/codex-m/{s}.txt",
        "names": "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/{d}/entity2text.txt"}
for d, _ in DATASETS:
    (ROOT / "data" / d).mkdir(parents=True, exist_ok=True)
    for s in ("train", "valid", "test") + (() if d == "CoDEx-M" else ("entity2text",)):   # names: cards only
        f = ROOT / "data" / d / f"{s}.txt"
        if not f.exists():
            url = URLS["names" if s == "entity2text" else "codex" if d == "CoDEx-M" else "split"].format(d=d, s=s)
            print("downloading", url)
            urllib.request.urlretrieve(url, f)
    n = {s: sum(1 for _ in open(ROOT / "data" / d / f"{s}.txt", encoding="utf-8")) for s in ("train", "valid", "test")}
    print(f"{d:10s} train {n['train']:>7,}  valid {n['valid']:>6,}  test {n['test']:>6,} triples")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


bad = [p for dg, p in (l.split() for l in open("checksums.sha256")) if p.startswith("*data") and sha256(p.lstrip("*")) != dg]
print("dataset checksums:", "all match the paper's data" if not bad else f"MISMATCH in {bad}")

# %% [markdown]
# ## 2. Training the models
#
# **The model family.** TuckER scores a candidate tail `t` for the query `(h, r, ?)` as
#
# $$\text{logit}(h,r,t) \;=\; \Big[\,\mathrm{BN}_1\big(\mathrm{BN}_0(e_h)^\top W_r\big)\Big]\cdot e_t,
# \qquad W_r[a,b] = \sum_p w_r[p]\, G[p,a,b],$$
#
# where `G` is a learned three-way core tensor (relation × head × tail). DistMult and ComplEx are
# the same model with a **fixed** core: a super-diagonal one, and one encoding the complex product
# (Balažević et al., 2019). So one explanation method covers all three. ComplEx has no BatchNorm.
#
# **What is trained.**
# * The nine models analysed in the paper, `{FB15k-237, WN18RR, CoDEx-M} × {TuckER, DistMult, ComplEx}`.
#   CoDEx-M uses the FB15k-237 hyper-parameters, fixed before training and not tuned.
#   They use the original TuckER recipe: 1-N scoring, binary cross-entropy with label smoothing,
#   Adam, and the published hyper-parameters (`xtucker/models.py`). TuckER trains for 500 epochs,
#   the others for 300.
# * Two **reference models `M0`** (TuckER, 200 epochs, seed 0) for the retraining study in §8. They
#   are shorter because that study retrains the model 14 times per dataset.
#
# **Expected test MRR** (filtered): FB15k-237 TuckER ≈ 0.354, WN18RR TuckER ≈ 0.460. That is close
# to the published TuckER results (0.358, 0.470); the small gap comes from a different seed and
# framework version. DistMult and ComplEx score lower, as expected.
#
# Training is deterministic for a fixed seed, GPU and software stack. The training loss is in the
# log; on WN18RR it falls to ≈ 0.0004 by epoch 25, and on FB15k-237 to ≈ 0.0018.

# %% [markdown]
# **Shortcut: released checkpoints.** Training all eleven models takes ≈ 12 h. With
# `DOWNLOAD_RELEASED_CHECKPOINTS = True`, a missing checkpoint is downloaded from the GitHub
# release and checked against the SHA-256 in `checksums.sha256`. The training steps below then see
# that their outputs exist and skip. Set it to `False`, or put `"train"` in `FORCE`, to train
# yourself.

# %%
CKPT_SHA = {p.lstrip("*"): dg for dg, p in (l.split() for l in open("checksums.sha256")) if p.startswith("*checkpoints")}
if DOWNLOAD_RELEASED_CHECKPOINTS and not (FORCE_ALL or "train" in FORCE):
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for rel, digest in sorted(CKPT_SHA.items()):
        f = ROOT / rel
        if f.exists():
            continue
        url = f"https://github.com/{REPO}/releases/download/{RELEASE_TAG}/{f.name}"
        print("downloading", url)
        urllib.request.urlretrieve(url, str(f) + ".part")
        os.replace(str(f) + ".part", f)
    bad = [rel for rel, digest in CKPT_SHA.items() if (ROOT / rel).exists() and sha256(ROOT / rel) != digest]
    print("checkpoint checksums:", "all match the released models" if not bad else f"MISMATCH in {bad}")

# %%
for d, s in DATASETS:
    for k in KINDS:
        step("train", f"train_{s}_{k}", f"checkpoints/{s}_{k}_s0.pth",
             ["scripts/train_model.py", "--data", d, "--kind", k, "--out", f"checkpoints/{s}_{k}_s0.pth"])
    if (d, s) not in DATASETS2:
        continue
    step("train", f"train_{s}_M0", f"checkpoints/{s}_tucker_ret_e200.pth",
         ["scripts/train_model.py", "--data", d, "--kind", "tucker", "--epochs", "200", "--eval_every", "0",
          "--out", f"checkpoints/{s}_tucker_ret_e200.pth"])

rows = []
for d, s in DATASETS:
    for k in KINDS + ["tucker_ret_e200"]:
        f = f"checkpoints/{s}_{k}_metrics.json" if k == "tucker_ret_e200" else f"checkpoints/{s}_{k}_s0_metrics.json"
        if Path(f).exists():
            t = jload(f)["test"]
            rows.append([d, k.replace("tucker_ret_e200", "TuckER M0 (200 ep.)"), *(round(t[m], 3) for m in ("MRR", "H@1", "H@3", "H@10"))])
display(pd.DataFrame(rows, columns=["dataset", "model", "MRR", "H@1", "H@3", "H@10"]))

# %% [markdown]
# ## 3. The method: an exact decomposition, on a real prediction
#
# **Key observation.** At prediction time, dropout is off and BatchNorm uses frozen statistics,
# so each BatchNorm layer is just an affine map, `BN(z) = a ⊙ z + c`, with
# `a = γ/√(σ²+ε)` and `c = β − a ⊙ μ`. The logit is therefore a sum of products. It splits
# **exactly**, with no sampling and no approximation, into
#
# $$\text{logit}(h,r,t) = \underbrace{\textstyle\sum_{p,a,b} G_{pab}\, w_r[p]\,\big(a_0\odot(e_h-\bar e)\big)_a\,(a_1\odot e_t)_b}_{S_\text{head}\text{: evidence specific to } h}
# + \underbrace{\textstyle\sum_{p,a,b} G_{pab}\, w_r[p]\,(a_0\odot\bar e + c_0)_a\,(a_1\odot e_t)_b}_{S_\text{prior}\text{: relation} \to \text{tail pattern}}
# + \underbrace{c_1\cdot e_t}_{S_\text{bias}\text{: answer offset}}$$
#
# Here `ē` is the reference head, the mean entity embedding, i.e. "an average entity". The summands
# `C[p,a,b]` attribute the logit to single latent interactions, also exactly. Two refinements:
# * **Contrastive version.** `C(t) − C(t')` answers "why `t` rather than `t'`?". It sums to the
#   logit gap.
# * **Centred shares.** The raw `S_bias` is a large, nearly constant negative offset, so shares
#   are reported with `e_t` replaced by `e_t − mean(E)`. Every term is linear in `e_t`, so this
#   removes per-query constants without changing any ranking.
#
# The next cell computes all of this **from the raw weights** in a few lines and compares it with
# the model's own forward pass.

# %%
from xtucker.data import load_kg
from xtucker.models import load_checkpoint

kg = load_kg("FB15k-237")
model = load_checkpoint("checkpoints/fb15k237_tucker_s0.pth", kg, "tucker", device="cuda" if torch.cuda.is_available() else "cpu")
dev = model.E.weight.device
names = {}
for l in open("data/FB15k-237/entity2text.txt", encoding="utf-8"):
    key, val = l.rstrip("\n").split("\t", 1)
    names[key] = val.split(",")[0].strip()
name = lambda i: names.get(kg.entities[i], kg.entities[i])


def bn_affine(bn):                       # eval-mode BatchNorm = a * z + c
    a = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    return a, bn.bias.detach() - a * bn.running_mean


a0, c0 = bn_affine(model.bn0)
a1, c1 = bn_affine(model.bn1)
E, R, G = model.E.weight.detach(), model.R.weight.detach(), model.W.detach()
ebar = E.mean(0)                          # reference head: the mean entity

# an example: (Daniel Inouye, legislative sessions, ?) -> 95th United States Congress
h = kg.entities.index(next(k for k, v in names.items() if v == "Daniel Inouye"))
t = kg.entities.index(next(k for k, v in names.items() if v == "95th United States Congress"))
all_true = kg.all_true()
# the relation linking them in the data (several FB15k-237 relation names contain "legislative_sessions")
r = next(i for i, x in enumerate(kg.relations) if "legislative_sessions" in x and t in all_true[(h, i)])

with torch.no_grad():
    Wr = torch.einsum("p,pab->ab", R[r], G)                                  # relation-specific matrix
    S_head = (a0 * (E[h] - ebar)) @ Wr @ (a1 * E[t])
    S_prior = (a0 * ebar + c0) @ Wr @ (a1 * E[t])
    S_bias = c1 @ E[t]
    C = torch.einsum("pab,p,a,b->pab", G, R[r], a0 * E[h] + c0, a1 * E[t])   # 8 million latent interactions
    logit = model.logits(torch.tensor([h], device=dev), torch.tensor([r], device=dev))[0, t]

print(f"query: ({name(h)}, {kg.relations[r]}, ?)\nanswer: {name(t)}\n")
print(f"model logit                      {float(logit):+.6f}   (probability {float(torch.sigmoid(logit)):.2f})")
print(f"S_head + S_prior + S_bias        {float(S_head + S_prior + S_bias):+.6f}   = {float(S_head):+.2f} {float(S_prior):+.2f} {float(S_bias):+.2f}")
print(f"sum of all C entries + S_bias    {float(C.sum() + S_bias):+.6f}")
print(f"largest error                    {max(abs(float(S_head + S_prior + S_bias - logit)), abs(float(C.sum() + S_bias - logit))):.1e}")

with torch.no_grad():   # centred shares and the prior-support test
    et = E[t] - E.mean(0)
    cen = torch.stack([(a0 * (E[h] - ebar)) @ Wr @ (a1 * et), (a0 * ebar + c0) @ Wr @ (a1 * et), c1 @ et]).abs()
    L0 = ((a0 * ebar + c0) @ Wr * a1) @ E.t() + E @ c1                     # score every tail WITHOUT the head
    others = [x for x in all_true[(h, r)] if x != t]
    L0[others] = -float("inf")
print(f"\ncentred shares: head {100*cen[0]/cen.sum():.0f}%, relation prior {100*cen[1]/cen.sum():.0f}%, offset {100*cen[2]/cen.sum():.0f}%")
print(f"rank of the answer without any head information: {int((L0 >= L0[t]).sum())}  "
      "(1 would mean 'prior-supported': the model would give this answer for an average entity)")

# %% [markdown]
# The prediction depends on Daniel Inouye: without the head term the answer falls to rank 14.
# The paper asks this question of **every** correct prediction. Nearly half of TuckER's correct
# FB15k-237 answers stay first with no information about the queried entity: the general pattern
# of the relation suffices. (This does not mean the model ignored the entity, whose own evidence
# may point to the same answer.) §5 shows that this pattern tracks how often each answer occurs
# with the relation in the training data.
#
# ## 4. Exactness and link prediction (Table I)
# `verify_checkpoint.py` recomputes the filtered ranking metrics. It also checks
# `S_head + S_prior + S_bias = logit` on **every** test query of every model, 40,932 on FB15k-237,
# 6,268 on WN18RR and 20,622 on CoDEx-M. The expected maximum error is about 1e-5, i.e. float32 rounding.

# %%
for d, s in DATASETS:
    for k in KINDS:
        step("analyses", f"verify_{s}_{k}", f"results/verify_{s}_{k}.json",
             ["scripts/verify_checkpoint.py", "--data", d, "--kind", k, "--ckpt", f"checkpoints/{s}_{k}_s0.pth",
              "--out", f"results/verify_{s}_{k}.json"])
rows = []
for d, s in DATASETS:
    for k in KINDS:
        v = jload(f"results/verify_{s}_{k}.json")
        rows.append([d, k, *(round(v["test_filtered"][m], 3) for m in ("MRR", "H@1", "H@3", "H@10")), f"{v['exactness_abs_err']['max']:.1e}"])
display(pd.DataFrame(rows, columns=["dataset", "model", "MRR", "H@1", "H@3", "H@10", "max |error| of decomposition"]))

# %% [markdown]
# ## 5. Where the evidence comes from, head invariance and counting (Table II, Fig. 1)
# For each model, `source_analysis.py` runs over all test queries. It computes the three sources,
# their centred shares, and the **prior-support test**: is the answer still ranked first using only
# `S_prior + S_bias`? Ties count against the answer. The script runs three times, once per
# reference head:
# * the mean entity (the paper's default);
# * zero;
# * the BatchNorm mean.
#
# The other two references are a robustness check, because the head/prior boundary depends on the
# reference.
#
# The head/prior boundary depends on the reference, so `head_invariance.py` adds a
# **reference-free** test. It asks the unmodified model the same query with 100 other heads of the
# same relation, and counts how often the answer stays first.
#
# A prediction that is *prior-supported* should also be *head-invariant*. The two tests agree on
# 81–86% of FB15k-237 predictions and 98–100% of WN18RR predictions.
#
# **What to expect.**
# * About half of FB15k-237's correct top-1 predictions are prior-supported (TuckER 45%).
# * On FB15k-237 the prior tracks plain training counts: the two margins of the correct answers
#   correlate at 0.88-0.95.
# * The counts alone predict head invariance slightly **better** than the decomposition (AUC 0.96
#   vs 0.93 for TuckER). What the decomposition adds is evidence about the *model*: for 23% of the
#   correct answers that are also the most frequent ones, the model's own prior does not suffice.
# * Almost none of WN18RR's are (0–2%). WordNet answers depend on the specific synset.

# %%
for d, s in DATASETS:
    for k in KINDS:
        ck = f"checkpoints/{s}_{k}_s0.pth"
        for ref, suffix in (("zero", ""), ("bn_mean", "_refmean"), ("entity_mean", "_refent")):
            step("analyses", f"sources_{s}_{k}{suffix}", f"results/sources/{s}_{k}{suffix}.json",
                 ["scripts/source_analysis.py", "--data", d, "--kind", k, "--ckpt", ck, "--reference", ref,
                  "--out", f"results/sources/{s}_{k}{suffix}.json"])
        step("analyses", f"invariance_{s}_{k}", f"results/invariance/{s}_{k}.json",
             ["scripts/head_invariance.py", "--data", d, "--kind", k, "--ckpt", ck,
              "--sources", f"results/sources/{s}_{k}_raw.npz", "--out", f"results/invariance/{s}_{k}.json"])
        step("analyses", f"frequency_{s}_{k}", f"results/frequency/{s}_{k}.json",
             ["scripts/frequency_baseline.py", "--data", d, "--kind", k, "--ckpt", ck, "--stem", f"{s}_{k}"])
        step("analyses", f"prior_vs_counts_{s}_{k}", f"results/frequency/{s}_{k}_prior_vs_counts.json",
             ["scripts/prior_vs_counts.py", "--data", d, "--kind", k, "--ckpt", ck, "--stem", f"{s}_{k}"])

rows = []
for d, s in DATASETS:
    for k in KINDS:
        z, inv = np.load(f"results/sources/{s}_{k}_refent_raw.npz"), np.load(f"results/invariance/{s}_{k}_per_query.npy")
        top1 = np.where(z["ranks"] == 1)[0]
        v, ps = inv[top1], (z["agnostic_rank"] == 1)[top1]
        ok = ~np.isnan(v); v, ps = v[ok], ps[ok]
        c = jload(f"results/sources/{s}_{k}_refent.json")["rank1"]["centred"]
        pct = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * float(x))
        rows.append([d, k, pct(ps.mean()), pct(np.mean(v > 0.5)), pct(v[ps].mean() if ps.any() else None),
                     pct(v[~ps].mean() if (~ps).any() else None), pct(np.mean(ps == (v > 0.5))),
                     pct(c["share_head"]), pct(c["share_prior"]), pct(c["share_bias"])])
display(pd.DataFrame(rows, columns=["dataset", "model", "prior-supported %", "head-invariant %", "inv. | PS",
                                    "inv. | head-reliant", "agreement %", "head share %", "prior share %", "offset share %"]))

rows = []
for d, s in DATASETS:
    for k in KINDS:
        q, p = jload(f"results/frequency/{s}_{k}.json"), jload(f"results/frequency/{s}_{k}_prior_vs_counts.json")
        t1 = q["top1"]
        rows.append([d, k, round(100 * t1["freq_top1"]), round(q["freq_lp_test"]["H@1"], 3), round(q["model_H@1"], 3),
                     t1["spearman_exact_vs_freq_margin"], t1["auc_invariance_freq_margin"], t1["auc_invariance_exact_margin"],
                     p["seen_auc"]["query_weighted"], p["rho_seen"]["query_weighted"]])
display(Markdown("**The counting baseline.** It ranks answers by how often they occur with the relation in training."))
display(pd.DataFrame(rows, columns=["dataset", "model", "correct answers that are also the most frequent %", "counting H@1", "model H@1",
                                    "margin corr. (prior, counts)", "AUC counts -> invariance", "AUC prior -> invariance",
                                    "prior: seen vs unseen AUC", "prior: Spearman with counts, seen"]).round(3))

# %% [markdown]
# ## 6. Dimension-level deletion (Table III)
# **Is the attribution faithful?** For each of the 10,637 (FB15k-237) and 2,701 (WN18RR) correct
# top-1 test predictions, the test:
# * removes the `k` core interactions that each method ranks highest, setting them to zero;
# * checks whether the answer loses rank 1.
#
# A faithful attribution should break the prediction with few deletions. The methods compared:
# * exact `C`;
# * the exact contrastive attribution against the strongest competitor;
# * `|C|`;
# * weight-magnitude baselines `|w_r G|` and `|G|`;
# * the legacy (axis-swapped) attribution of the original project;
# * random.
#
# IG and Grad×Input are positive multiples of `C`, which the paper proves and the script checks
# with autograd. So they select the same entries as `C`.
#
# **What to expect at 1,000 deleted entries.**
# * Contrastive breaks 58% (FB15k-237) and 79% (WN18RR) of predictions.
# * Weight magnitudes break 0.3–0.6%, random 0–0.1%.
# * Deleting by logit size alone is a tautology, which is why rank-based and retraining-based
#   tests are used.

# %%
step("dims", "dims_fb15k237", "results/dim/fb15k237_tucker/summary.json",
     ["scripts/dimension_eval.py", "--data", "FB15k-237", "--kind", "tucker", "--ckpt", "checkpoints/fb15k237_tucker_s0.pth",
      "--out", "results/dim/fb15k237_tucker", "--n_verify", "5"])
step("dims", "dims_wn18rr", "results/dim/wn18rr_tucker/summary.json",
     ["scripts/dimension_eval.py", "--data", "WN18RR", "--kind", "tucker", "--ckpt", "checkpoints/wn18rr_tucker_s0.pth",
      "--out", "results/dim/wn18rr_tucker", "--n_verify", "50"])
step("dims", "dims_codexm", "results/dim/codexm_tucker/summary.json",
     ["scripts/dimension_eval.py", "--data", "CoDEx-M", "--kind", "tucker", "--ckpt", "checkpoints/codexm_tucker_s0.pth",
      "--out", "results/dim/codexm_tucker", "--n_verify", "5"])
rows = []
for m in ["contrastive", "exact", "exact_abs", "Wr_mag", "W_mag", "legacy_abs", "random"]:
    row = [m]
    for d, s in DATASETS:
        S = jload(f"results/dim/{s}_tucker/summary.json")["core"]
        row += [round(100 * S["methods"][m]["flip_rate"][S["k"].index(kk)], 1) for kk in (1000, 10000)]
    rows.append(row)
display(pd.DataFrame(rows, columns=["method", "FB % broken @1e3", "FB @1e4", "WN % broken @1e3", "WN @1e4", "CoDEx % broken @1e3", "CoDEx @1e4"]))

# %% [markdown]
# ## 7. Explanation cards (Sect. V)
# Exact attributions over 8 million latent interactions are faithful, but nobody can read them
# directly. The card turns them into answers to the questions an end user asks, following the XAI
# question bank of Liao et al. (2020):
# 1. What is predicted, and how confident is it?
# 2. **Would the model answer the same without this entity?** The centred source shares, plus the
#    prior-support test.
# 3. Why this answer rather than the runner-up? The exact contrastive split.
# 4. Which known facts support it? Shown **only** for predictions that depend on the head;
#    listing facts for a prior-supported prediction would suggest a reason that is not the real one.
# 5. For experts: the latent factors that carry the evidence.

# %%
for d, s in DATASETS2:
    step("cases", f"cases_{s}", f"results/case_studies/{s}.md",
         ["scripts/case_studies.py", "--data", d, "--ckpt", f"checkpoints/{s}_tucker_s0.pth",
          "--out", f"results/case_studies/{s}.md", "--n", "6"])
cards = open("results/case_studies/fb15k237.md", encoding="utf-8").read().split("\n### ")
display(Markdown("### " + cards[1]))      # a head-reliant prediction
display(Markdown("### " + cards[4]))      # a prior-supported prediction

# %% [markdown]
# ## 8. Training-fact explanations, checked by full retraining (Table IV)
# Users ask "which known facts made the model say this?". Five methods each name the head's
# training facts that matter most:
# * **Kelpie**, re-implemented for TuckER;
# * **CRIAGE**, on the head embedding;
# * **TracIn**;
# * **gradient cosine**;
# * **DAR**, our small variant of gradient cosine, re-weighted as the decomposition suggests;
# * **random**, as the noise floor.
#
# **The test of necessity** (Kelpie's protocol):
# 1. Take 100 test predictions that `M0` ranks first.
# 2. For each method, remove the union of its top-`k` facts (`k ∈ {1, 3}`) from the training set,
#    in both directions.
# 3. Retrain from scratch with the same seed.
# 4. Count how many predictions lose rank 1.
#
# This means 14 retrains per dataset: 5 methods plus random, × 2 values of `k`, + 2 controls.
#
# Two design points make the comparison fair.
# * **Removal-invariant training.** The minibatch order is fixed by the *full* training set, so a
#   retrain differs from `M0` only in the removed facts. The same-seed control reproduces all 100
#   predictions.
# * **Matched controls.**
#   * Retraining with another seed and nothing removed measures run-to-run noise.
#   * Random removal of the same number of facts is the floor each method must beat. This is
#     tested with a paired exact McNemar test and Holm correction.
#
# The DAR variant (dot or cosine) is chosen on **validation** data with a cheap proxy, before any
# test retraining. Afterwards, a 500-prediction proxy on test data complements the 100 retrained
# predictions.
#
# **What to expect.**
# * **FB15k-237:** at `k=3`, DAR, Kelpie, TracIn and gradient cosine flip about twice as many
#   predictions as random (≈20 vs 9), with no significant difference among the four.
# * **Prior-supported predictions do not flip at `k=1`** for DAR or Kelpie, but this is **not** a
#   confirmation of the label. Random removal does not flip them either, and they are won by larger
#   margins. `margin_check.py` compares margin-matched pairs, where the difference is not
#   significant for DAR.
# * **WN18RR:** every method flips about 80% at `k=1`, against 23% for random. All of them find the
#   training fact that is the predicted triple in reverse, a known WN18RR shortcut through
#   symmetric relations.
# * **Cost:** gradient cosine and DAR take ≈ 3–4 ms per explanation, Kelpie ≈ 3 s.
#
# **Time:** about 55 min per retrain on FB15k-237 and 25 min on WN18RR. Finished retrains are kept,
# so this cell resumes after an interruption.

# %%
for d, s in DATASETS2:
    M0 = f"checkpoints/{s}_tucker_ret_e200.pth"
    P = f"results/facts/{s}_proxy_valid.json"
    step("facts", f"proxy_valid_{s}", P, ["scripts/fact_proxy_eval.py", "--data", d, "--ckpt", M0, "--split", "valid",
                                           "--n", "200", "--out", P])
    variant = subprocess.run([sys.executable, "scripts/pick_dar_variant.py", P], capture_output=True, text=True,
                             check=True).stdout.strip()
    print(f"  DAR variant chosen on validation for {d}: {variant}")
    step("facts", f"necessity_{s}", f"results/necessity/{s}/summary.json",
         ["scripts/necessity_retrain.py", "--data", d, "--ckpt", M0, "--epochs", "200", "--n", "100", "--k", "1", "3",
          "--dar_variant", variant, "--out", f"results/necessity/{s}"])
    step("facts", f"proxy_test_{s}", f"results/facts/{s}_proxy_test.json",
         ["scripts/fact_proxy_eval.py", "--data", d, "--ckpt", M0, "--split", "test", "--n", "500",
          "--out", f"results/facts/{s}_proxy_test.json", "--methods", f"DAR-{variant}", "TracIn", "GradCos", "CRIAGE", "Kelpie", "Random"])

step("facts", "margin_check", "results/necessity/fb15k237/margin_check.json", ["scripts/margin_check.py"])
rows = []
for meth in ["Kelpie", "CRIAGE", "TracIn", "GradCos", "DAR-cos", "Random"]:
    row = [meth]
    for d, s in DATASETS2:
        for k in (1, 3):
            f = Path(f"results/necessity/{s}/retrain_{meth}_k{k}.json")
            row.append(int((np.array(jload(f)["ranks"]) > 1).sum()) if f.exists() else None)
    rows.append(row)
for c, lab in (("control", "same seed, nothing removed"), ("control_s1", "other seed, nothing removed")):
    rows.append([lab] + [int((np.array(jload(f"results/necessity/{s}/retrain_{c}_k0.json")["ranks"]) > 1).sum())
                         for _, s in DATASETS2 for _ in (1, 3)])
display(Markdown("**Predictions (of 100) that lose rank 1 after removal and retraining**"))
display(pd.DataFrame(rows, columns=["method", "FB k=1", "FB k=3", "WN k=1", "WN k=3"]))
mc = jload("results/necessity/fb15k237/margin_check.json")
print(f"FB15k-237 median margin: prior-supported {mc['median_margin_PS']:.2f}, head-reliant {mc['median_margin_HR']:.2f} logits")
display(pd.DataFrame([[k_, v["flips_PS"], v["flips_HR"], v["matched_flips_PS"], v["matched_flips_HR"], round(v["matched_fisher_p"], 3)]
                      for k_, v in mc["runs"].items()],
                     columns=["run", f"PS flips (of {mc['n_PS']})", f"HR flips (of {mc['n_HR']})",
                              f"matched PS flips (of {mc['n_matched_pairs']})", "matched HR flips", "Fisher p (matched)"]))

# %% [markdown]
# ## 9. The paper's tables, numbers and figures
# `make_tables.py` writes every LaTeX table body and **every number quoted in the text** as a macro
# in `paper/generated/numbers.tex`. `make_figures.py` draws the figures. The paper includes these
# files directly, so no number is ever copied by hand.

# %%
step("paper", "make_tables", [], ["scripts/make_tables.py"])
step("paper", "make_figures", [], ["scripts/make_figures.py"])
macros = re.findall(r"\\newcommand\{\\num(\w+)\}\{(.*)\}", open("paper/generated/numbers.tex", encoding="utf-8").read())
print(f"{len(macros)} number macros, e.g.:")
for k_, v_ in macros[:12]:
    print(f"  \\num{k_:<22} {v_}")
for f in ("fig_frequency", "fig_invariance", "fig_deletion"):
    display(Markdown(f"**{f}**")); display(Image(f"paper/generated/{f}.png", width=520))

# %% [markdown]
# ## 10. Verification
# Two independent checks close the loop.
# * **Unit tests** (`tests/`, 38 tests):
#   * exactness for every family member, at random weights and random BatchNorm statistics;
#   * centring preserves the ranking;
#   * removal-invariant training is bit-identical on full data.
# * **`notebooks/verify_results.ipynb`** re-derives every paper number from the checkpoints and
#   result files. It uses **separately written** code: its own filtered ranking, BatchNorm folding,
#   brute-force core ablation through the model's forward pass, replay of the random head draws,
#   and McNemar and Holm tests via SciPy. It compares each number with the result files, the
#   tables and the macros: 320 checks, PASS or FAIL each.

# %%
if RUN_VERIFICATION:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "tests"], cwd=ROOT, capture_output=True, text=True)
    print("unit tests:", r.stdout.strip().splitlines()[-1])
    subprocess.run([sys.executable, "notebooks/py2ipynb.py", "verify_results"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", "notebooks/verify_results.ipynb"], cwd=ROOT, check=True, capture_output=True)
    nb = jload("notebooks/verify_results.ipynb")
    out = "".join("".join(o.get("text", "")) for o in nb["cells"][-1].get("outputs", []))
    print(out.strip())
    print(f"(verification took {(time.time()-t0)/60:.0f} min; details in notebooks/verify_results.ipynb)")

# %% [markdown]
# ## Run summary

# %%
summary = pd.DataFrame(STEP_LOG, columns=["stage", "step", "status", "seconds"])
display(summary.groupby(["stage", "status"]).size().unstack(fill_value=0))
print(f"compute time spent in this run: {summary.seconds.sum()/3600:.2f} h")
print("Paper: paper/ieee/main.tex (tables, figures and numbers from paper/generated/).")
