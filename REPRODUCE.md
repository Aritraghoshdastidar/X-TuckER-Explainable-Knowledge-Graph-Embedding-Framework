# Reproducing and verifying the paper's results

**Single entry point: [`notebooks/reproduce_all.ipynb`](notebooks/reproduce_all.ipynb).**
Run it top to bottom and it reproduces the whole project, explaining each step:
* data download and checksums;
* training of all 11 models;
* an inline walk-through of the exact decomposition on a real prediction;
* every experiment, with its result table shown as it finishes;
* the paper's tables, macros and figures;
* the unit tests and the independent verification notebook.

It is resumable: finished steps are skipped, so re-running it with the released checkpoints and
results takes about 40 minutes. `reproduce.sh` runs the same steps from a shell.

**On Google Colab:**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/blob/main/notebooks/reproduce_all.ipynb)

1. Choose a T4 GPU runtime.
2. Run all cells.

The first cell mounts Google Drive, clones the repository there, installs the requirements and
downloads the 11 checkpoints from the [`v2.0` release](https://github.com/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/releases/tag/v2.0),
checking each one's SHA-256. The whole notebook then re-checks everything in about an hour.

A from-scratch run on a T4 takes roughly 1.5–2× the GPU times below. That spans several Colab
sessions, and the notebook resumes from Drive each time.

**Checkpoints.** The `*.pth` files are not in git. They are attached to the release `v2.0`, and
the notebook downloads any that are missing. From a shell:
```bash
for f in {fb15k237,wn18rr,codexm}_{tucker,distmult,complex}_s0 fb15k237_tucker_ret_e200 wn18rr_tucker_ret_e200; do
  curl -L -o checkpoints/$f.pth https://github.com/Aritraghoshdastidar/X-TuckER-Explainable-Knowledge-Graph-Embedding-Framework/releases/download/v2.0/$f.pth; done
```

You can check the paper at three levels of effort. Every number in `paper/ieee/main.tex` comes
from a file under `results/`. `scripts/make_tables.py` turns those files into
`paper/generated/numbers.tex` and the tables, so no number is typed by hand.

| Level | What it shows | Command | GPU time |
|---|---|---|---|
| **A. Verify** | Every paper number re-derived from the released checkpoints and result files with independent code; PASS/FAIL per claim | `jupyter notebook notebooks/verify_results.ipynb` (or `bash reproduce.sh verify`) | ~35 min |
| **A+. Verify with one retrain** | As A, plus one full retraining run re-done and compared bit for bit | set `RUN_RETRAIN = True` in the notebook | +25 min (WN18RR) |
| **B. Re-run analyses** | All analyses re-run from the checkpoints (no training) | `FORCE=1 bash reproduce.sh analyses dims cases paper verify` | ~1 h |
| **C. From scratch** | Everything, starting from the raw datasets | `bash reproduce.sh` | ~34 h |

Level C is resumable: each step is skipped when its output already exists, and the retraining
step keeps finished retrains.

## Environment

The results were produced with:
* Python 3.13.7, PyTorch 2.7.1 (CUDA 11.8), NumPy 2.3.4, SciPy 1.16.3, pandas 2.3.3, matplotlib 3.10.7;
* one NVIDIA GeForce RTX 4050 Laptop GPU (6 GB).

```bash
pip install -r requirements.txt jupyter nbconvert
bash scripts/get_data.sh                 # FB15k-237, WN18RR and CoDEx-M splits + entity names
sha256sum -c checksums.sha256            # data and checkpoints are byte-identical to ours
```

**Determinism.** Training is deterministic for a fixed seed on a fixed GPU and software stack.
A same-seed retrain on unmodified data reproduces all 100 explained predictions (Table IV), and
the notebook's optional retrain must match the saved ranks bit for bit. On other hardware or
library versions, expect small numeric differences: link-prediction metrics within about ±0.003,
and retraining flip counts within a few predictions. Exactness errors stay below 1e-4 everywhere.

## File structure

```
X-TuckER-v2/
├── REPRODUCE.md              this file
├── reproduce.sh              the full pipeline, staged and resumable
├── checksums.sha256          SHA-256 of the dataset splits and the 11 checkpoints used in the paper
├── requirements.txt
├── xtucker/                  the method (library)
│   ├── data.py               dataset loading, reciprocal relations, filter sets
│   ├── models.py             TuckER / DistMult / ComplEx as one Tucker-family model, configs
│   ├── lp.py                 training (removal-invariant batch order) and filtered ranking
│   ├── decomposition.py      exact S_head / S_prior / S_bias split, core attributions, contrastive
│   ├── dimension_eval.py     dimension-level deletion test, IG/Grad×Input checks
│   ├── facts.py              DAR, Kelpie (re-impl.), CRIAGE, TracIn, gradient cosine, random
│   └── stats.py              bootstrap CIs, Wilcoxon, exact McNemar, Holm
├── scripts/                  one script per experiment (inputs: checkpoints, outputs: results/)
├── tests/                    unit tests: exactness for every family member, training invariance
├── notebooks/
│   ├── reproduce_all.ipynb   the whole project in one notebook, explained (executed copy)
│   ├── reproduce_all.py      its source, percent format
│   ├── verify_results.ipynb  independent re-derivation of every paper number (executed copy)
│   ├── verify_results.py     its source, percent format (reviewable diff)
│   └── py2ipynb.py           rebuilds the .ipynb files from the .py sources
├── checkpoints/              trained models (*.pth) + training logs and metrics
├── data/                     datasets (downloaded by scripts/get_data.sh)
├── results/                  every experiment output (json, npz, jsonl, logs)
├── paper/
│   ├── ieee/main.tex         IJCNN 2027 submission
│   ├── generated/            tables, figures, numbers.tex — all written by make_tables/make_figures
│   └── refs.bib
└── legacy/                   the original project notebooks (not used for any result)
```

The following outputs are **not paper results**. They are kept for the record:
* `results/*_dev/` — development runs;
* `results/necessity/fb15k237/superseded_reshuffle/` — retrains from before the batch-order fix.
  They are invalid because removing facts reshuffled the minibatches; see `xtucker/lp.py`.

## Claim → script → output → paper

| Paper item | Produced by | Output file(s) | In the paper as | Verified in notebook § |
|---|---|---|---|---|
| Table I: link prediction, exactness | `train_model.py`, `verify_checkpoint.py` | `checkpoints/*_s0.pth`, `results/verify_*.json` | `tab_lp.tex`, `\numexactMaxErr` | 2, 3 |
| Table II: prior support, centred shares | `source_analysis.py --reference entity_mean` | `results/sources/*_refent{.json,_raw.npz}` | `tab_sources.tex`, `\num..PriorSupported`, `\num..Cen*` | 4 |
| Table II / Fig. 1: counting baseline | `frequency_baseline.py` | `results/frequency/*_{tucker,distmult,complex}.json`, `*_per_query.npz` | `tab_sources.tex`, `\num..Freq*`, `\num..Auc*`, `fig_frequency.pdf` | 5b |
| Prior against counts, per relation | `prior_vs_counts.py` | `results/frequency/*_prior_vs_counts.json` | `\num..SeenAuc*`, `\num..SeenRho*`, `\num..PriorMode*` | 5b |
| Table II: head invariance, agreement | `head_invariance.py` | `results/invariance/*{.json,_per_query.npy}` | `tab_sources.tex`, `\num..Inv*`, `\numagree*` | 5 |
| Reference robustness (zero / BN mean) | `source_analysis.py` (default, `bn_mean`) | `results/sources/*.json`, `*_refmean.json` | `\numrefSens*`, `\numcomplexAgree*` | — (same code path as §4) |
| IG / Grad×Input = exact C | derivation; `dimension_eval.py --n_verify` | `results/dim/*/summary.json` (`ig_verification`) | Sect. III, `\num..nVerify` | 6 |
| Table III: dimension deletion | `dimension_eval.py` | `results/dim/*/{records.jsonl,summary.json}` | `tab_dims.tex`, `\num..Dim*` | 7 |
| DAR variant choice | `fact_proxy_eval.py --split valid`, `pick_dar_variant.py` | `results/facts/*_proxy_valid.json` | Sect. IV | — |
| Table IV: necessity by retraining | `necessity_retrain.py` | `results/necessity/*/{predictions,expl_*,retrain_*,summary}.json` | `tab_facts.tex`, `\num..Flips*` | 8 |
| Flips by prior support, with the margin check | `necessity_retrain.py` (summary), `margin_check.py` | `results/necessity/*/summary.json`, `results/necessity/fb15k237/margin_check.json` | `\num..Strat*`, `\numfbMargin*`, `\numfbMatched*` | 8 |
| WN18RR mirror facts | `make_tables.py` from the explanation files | `results/necessity/wn18rr/expl_*.json` | `\numwnMirror*`, `\numwnTopRelShare` | 8 |
| 500-prediction proxy | `fact_proxy_eval.py --split test` | `results/facts/*_proxy_test.json` | Sect. IV (qualitative) | — |
| Explanation cards (Sect. V) | `case_studies.py` | `results/case_studies/*.md` | worked example in text | 9 |

## Checkpoints

| File | Role | Epochs |
|---|---|---|
| `{fb15k237,wn18rr,codexm}_{tucker,distmult,complex}_s0.pth` | the nine analysed models (Tables I–III) | 500 (TuckER), 300 (others) |
| `{fb15k237,wn18rr}_tucker_ret_e200.pth` | `M0`, the reference model for the retraining protocol (Table IV) | 200 |

Each checkpoint has a `*.log` with its training loss curve and a `*_metrics.json` with its
validation and test metrics.

## Typical GPU times (RTX 4050 Laptop)

| Step | Time |
|---|---|
| TuckER, 500 epochs | FB15k-237 2.3 h; WN18RR 2.1 h; CoDEx-M 0.9 h |
| DistMult / ComplEx, 300 epochs | 1.0–1.4 h each; CoDEx-M 20 min each |
| One retrain (200 epochs) | FB15k-237 55 min; WN18RR 25 min (14 per dataset) |
| Sources, invariance and counting (per model) | 2–4 min |
| Dimension deletion | FB15k-237 6 min; WN18RR 5 min |
| Proxy evaluation, 500 predictions | 25–60 min |
