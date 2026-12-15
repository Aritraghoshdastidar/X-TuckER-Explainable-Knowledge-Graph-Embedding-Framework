# X-TuckER v2 — exact explanations for Tucker-family knowledge graph embeddings

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/blob/main/notebooks/reproduce_all.ipynb)

**Start here**

| You want to… | Open |
|---|---|
| run the whole project end to end (Colab or local) | [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb), also via the Colab badge above |
| check every number in the paper independently (320 checks) | [notebooks/verify_results.ipynb](notebooks/verify_results.ipynb) |
| understand the research and write the paper | [RESEARCH.md](RESEARCH.md): method, novelty, all results, reviewer risks, submission checklist |
| reproduce from the command line, or map a claim to its script | [REPRODUCE.md](REPRODUCE.md) and `bash reproduce.sh` |
| get the trained models | GitHub release [`v2.0`](https://github.com/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/releases/tag/v2.0) (11 checkpoints, SHA-256 in `checksums.sha256`) |
| read the paper draft | [paper/ieee/main.tex](paper/ieee/main.tex) (IJCNN 2027 format) |

**Main finding:** seen through an exact decomposition, these models often reproduce relation–answer
frequencies. On FB15k-237 the part of TuckER that ignores the queried entity is enough for 45% of its
correct top-1 answers, and it closely tracks how often each answer occurs with the relation in the
training data. The effect is smaller on CoDEx-M (18%) and absent on WN18RR.

X-TuckER explains link predictions of TuckER, DistMult and ComplEx **exactly**: no sampling,
no surrogate fitting, no approximation error. In evaluation mode, dropout is the identity and
BatchNorm uses frozen statistics, so each BatchNorm layer is an affine map
`BN(z) = a ⊙ z + c`. The deployed logit then splits into three human-readable parts:

```
logit(h, r, t) =  S_head   +   S_prior   +   S_bias
                  ─────────    ─────────     ──────────
                  evidence     relation→tail  per-answer offset
                  specific     prior (ignores (ignores h and r;
                  to head h    the head h)     from BatchNorm)

C[p,a,b] = G[p,a,b] · w_r[p] · x_h[a] · (a1 ⊙ e_t)[b],   x_h = a0 ⊙ e_h + c0
sum(C) + S_bias = logit        (exact; G is the relation-first core, as stored by TuckER)
```

On top of the decomposition the package provides:

* per-core-entry, per-latent-factor and **exact contrastive** ("why t rather than t'?") attributions;
* **prior support**, which says when the model would give the same answer without the queried entity,
  and a **counting baseline** that shows how much of this is plain relation–answer frequency;
* **training-fact explanations**: Kelpie (re-implemented for TuckER), CRIAGE, TracIn, gradient
  cosine, a decomposition-aligned variant of it (DAR), and a random baseline;
* evaluation tools: rank-flip deletion on full test sets and a necessary-explanation
  retraining protocol with bootstrap CIs, Wilcoxon/McNemar tests and Holm correction.

DistMult and ComplEx are TuckER models with fixed cores (Balažević et al., 2019), so one
explainer covers all three (`xtucker/models.py`).

## Install

```bash
pip install -r requirements.txt      # torch, numpy, scipy, pandas, matplotlib, ...
bash scripts/get_data.sh             # FB15k-237, WN18RR and CoDEx-M splits, entity names
# trained checkpoints (optional; otherwise train them, ≈12 h on one laptop GPU):
for f in {fb15k237,wn18rr,codexm}_{tucker,distmult,complex}_s0 fb15k237_tucker_ret_e200 wn18rr_tucker_ret_e200; do
  curl -L -o checkpoints/$f.pth https://github.com/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/releases/download/v2.0/$f.pth; done
sha256sum -c checksums.sha256        # data and checkpoints must match the paper's
```

The splits go in `data/<name>/{train,valid,test}.txt`.

## Quickstart

```python
from xtucker.data import load_kg
from xtucker.models import load_checkpoint
from xtucker.decomposition import ExactExplainer

kg = load_kg("FB15k-237")
model = load_checkpoint("checkpoints/fb15k237_tucker_s0.pth", kg, "tucker", device="cuda")
ex = ExactExplainer(model, reference="entity_mean")   # the paper's reference head

h, r, t = kg.test[0]
d = ex.explain(h, r, t)
print(d.logit, d.S_head, d.S_prior, d.S_bias)   # d.logit equals model.logits(...)[h, t]
c = ex.contrastive(h, r, t, t_foil=0)          # exact "why t rather than t_foil"
```

## Reproducing the experiments

**Everything in one notebook: [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb)** (data → training → every experiment → paper → verification, explained step by step).
Details in **[REPRODUCE.md](REPRODUCE.md)**: one-command pipeline (`bash reproduce.sh`), the claim → script → file → macro map,
and `notebooks/verify_results.ipynb`, which re-derives every paper number with independent code (PASS/FAIL per claim).

| Step | Command |
|---|---|
| Train a model (1-N, original TuckER recipe) | `python scripts/train_model.py --data FB15k-237 --kind tucker --out checkpoints/fb15k237_tucker_s0.pth` |
| All base models (sequential GPU queue) | `bash scripts/queue_base_models.sh` |
| Filtered LP metrics + exactness on every test query | `python scripts/verify_checkpoint.py --data FB15k-237 --ckpt checkpoints/fb15k237_tucker_s0.pth` |
| Rank-flip deletion (dimension level) | `python scripts/dimension_eval.py --data FB15k-237 --kind tucker --ckpt ... --out results/dim/fb15k237_tucker` |
| Source analysis (S_head / S_prior / S_bias; centred and margin shares; prior support) | `scripts/source_analysis.py` (`--reference entity_mean\|zero\|bn_mean`) |
| Reference-free head invariance (same answer for other heads?) | `scripts/head_invariance.py` |
| Counting baseline; prior against counts | `scripts/frequency_baseline.py`, `scripts/prior_vs_counts.py` |
| CoDEx-M: training and all analyses | `bash scripts/queue_codexm.sh` |
| Explanation cards and factor labels | `scripts/case_studies.py` |
| DAR variant selection (validation proxy) | `scripts/fact_proxy_eval.py` |
| Necessary explanations by full retraining | `scripts/necessity_retrain.py` (FB15k-237: `bash scripts/run_fb_facts.sh`) |
| Margin-matched re-analysis of the retraining | `scripts/margin_check.py` |
| Analyses on all final models + WN18RR retraining | `bash scripts/queue_stage3.sh` |
| Paper tables, number macros and figures | `python scripts/make_tables.py && python scripts/make_figures.py` |
| Unit tests (exactness for every family member) | `python -m pytest -q tests` |

Notes on the protocol:

- **Raw source magnitudes are not importance.** `S_bias` is a large, nearly constant negative
  offset, so shares are reported on *centred* sources (`e_t - mean(E)`, which removes per-query
  constants without changing the ranking) and on the margin to the runner-up.
- **The head/prior split depends on a reference head**, so claims about prior support
  rest on ranking tests (prior support, ties counted against the answer) and on the
  reference-free head-invariance check.
- **Retraining keeps the batch order fixed.** Minibatches are formed over the (head, relation)
  keys of the full training set in a seeded order, and removing facts only changes targets, so a
  full-data retrain is bit-identical to the explained model and a removal retrain differs only
  through the removed facts. Random removal of the same number of facts is the noise floor.

## Results

All numbers come from `results/` through `paper/generated/numbers.tex`. They are re-derived
independently by `notebooks/verify_results.ipynb`. See [RESEARCH.md](RESEARCH.md) for the full
tables.

* **Exactness.** Over all 67,822 reciprocal test queries, for all 9 models, the three-source
  decomposition reproduces the deployed logit (BatchNorm included) within 1.5e-5 (float32).
* **Link prediction** (filtered test MRR, single seed):

  | | TuckER | DistMult+BN | ComplEx |
  |---|---|---|---|
  | FB15k-237 | 0.354 | 0.332 | 0.300 |
  | WN18RR | 0.460 | 0.442 | 0.401 |
  | CoDEx-M (untuned) | 0.306 | 0.330 | 0.301 |

* **The models often reproduce relation–answer frequencies.** Share of correct top-1 answers:

  | | | TuckER | DistMult+BN | ComplEx |
  |---|---|---|---|---|
  | FB15k-237 | prior suffices | 45% | 55% | 57% |
  | | most frequent | 56% | 58% | 64% |
  | CoDEx-M | prior suffices | 18% | 23% | 25% |
  | | most frequent | 24% | 25% | 27% |
  | WN18RR | prior suffices | 0% | 2% | 0% |
  | | most frequent | 2% | 2% | 1% |

  *Prior suffices*: the answer stays first when the head is replaced by an average entity. *Most
  frequent*: the answer is also the first choice of a baseline that only counts training facts.
  Counting predicts which answers stay the same for other heads slightly better than the
  decomposition does on FB15k-237 (AUC 0.96 against 0.93). What the decomposition adds is evidence
  about the model: for 23% of the correct answers that are the most frequent choice, the model's own
  prior does not suffice.
* **Dimension-level deletion** (flip rate after zeroing 1,000 core entries, FB / WN):

  | Method | FB | WN |
  |---|---|---|
  | exact contrastive | 58% | 79% |
  | exact C | 43% | 37% |
  | weight magnitude | 0.3% | 0.4% |
  | random | 0.0% | 0.1% |

  Integrated Gradients and Grad×Input select the same entries as exact C.
* **Training-fact explanations under full retraining** (flips out of 100, k=3):

  | | Kelpie | Gradient cosine | DAR | Random |
  |---|---|---|---|---|
  | FB15k-237 | 19 | 20 | 20 | 9 |
  | WN18RR | 95 | 96 | 99 | 58 |
  | time per explanation | 2.8 s | 3 ms | 4 ms | – |

  The differences between the first three are not significant, which with 100 predictions does not
  show that they are equivalent.

**Correction (15 December 2026).** An earlier version said that retraining confirms the
prior-supported label, because removing the top fact flips 0 of 39 prior-supported predictions.
Random removal also flips 0 of 39, and these predictions are won by larger margins, so that result does
not confirm the label.

## What changed from v1

The legacy notebooks live in `legacy/`. They reshaped TuckER's relation-first core
`(d_r, d_e, d_e)` to `(d_e, d_r, d_e)` without permuting axes. With `d_r = d_e` this is a no-op
that silently swapped the head and relation modes, so the "exact attribution" explained a
different function from the model's. They also treated BatchNorm as non-decomposable. v2
fixes both: the attribution now reproduces the deployed logit exactly, BatchNorm included.
The legacy attribution is kept as a baseline (`legacy_abs` in `xtucker/dimension_eval.py`).

## Citation

```bibtex
@misc{xtucker2026,
  title  = {How Much of a Knowledge Graph Embedding Is a Frequency Table? Exact Explanations for the Tucker Family},
  author = {Aritra Ghosh Dastidar and Samrudhi Rao},
  year   = {2026},
  note   = {Code: X-TuckER v2}
}
```

Please also cite TuckER:

```bibtex
@inproceedings{balazevic2019tucker,
  title     = {TuckER: Tensor Factorization for Knowledge Graph Completion},
  author    = {Bala{\v{z}}evi{\'c}, Ivana and Allen, Carl and Hospedales, Timothy M.},
  booktitle = {EMNLP-IJCNLP},
  year      = {2019}
}
```

## Acknowledgements

X-TuckER builds on the TuckER architecture and reference implementation by Balažević, Allen and
Hospedales (https://github.com/ibalazevic/TuckER). Our parameter names match theirs, so original
TuckER checkpoints load unchanged.
