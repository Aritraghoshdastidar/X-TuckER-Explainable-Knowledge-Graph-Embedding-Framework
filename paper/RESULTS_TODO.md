# Placeholders in main.tex and where they come from

> **Obsolete.** This list belongs to the older LNCS draft. Use RESEARCH.md §12 for what is left to do.

All `\RES{key}` macros render red. Fill only from result files; never by hand-estimation.

| Key(s) | Meaning | Source (script → output) |
|---|---|---|
| one-sentence headline result (abstract) | main finding | after all experiments |
| exact-max-err, n-test-queries, fb-*-err, wn-*-err | exactness over all test queries, 6 models | `scripts/verify_checkpoint.py` → `results/verify_*.json` (`exactness_abs_err.max`) |
| fb-tk-mrr … wn-cx-h10 | filtered test LP metrics | `scripts/train_model.py` → `checkpoints/*_s0_metrics.json` |
| training-details | epochs, lr, decay, dropout per model | `xtucker/models.py` CONFIGS |
| explain-ms | ms per full explanation | timing in `scripts/source_analysis.py` (add if absent) |
| headline-bias-finding, s1–s44, sources-discussion | source shares (all/top-1), prior-supported fraction, median ρ per relation category | `scripts/source_analysis.py` → `results/sources/*.json, *.tex` |
| prior-supported fraction (s4, s12, …) | top-1 still top-1 with x_h := c0 | **needs implementing** (source_analysis or dimension_eval: head ablation of all dims under 'eh' intervention) |
| ref-sensitivity | sources with mean-entity reference vs zero reference | **needs implementing** (optional; small script) |
| rho-spearman, rho-ci, prior-flip, nonprior-flip, fig-reliance, strat-result | head reliance vs retraining effect | `scripts/necessity_retrain.py` summary + `xtucker.facts.head_reliance` |
| n-top1-fb, n-top1-wn, d1–d42, same-set-frac, dims-discussion, head-feature-discussion, baseline-discussion, fig-deletion | rank-flip deletion | `scripts/dimension_eval.py` → `results/dim/*/summary.json, deletion.pdf` |
| dar-variant | DAR variant chosen on validation proxy | `scripts/fact_proxy_eval.py` → `results/facts_dev/README.md` |
| n-pred, retrain-epochs, k-values, k-main, f1–f34, facts-discussion | retraining necessity table | `scripts/necessity_retrain.py` → summary JSON |
| conclusion-on-DAR | one sentence | after facts results |
| factor-label-example, case-study, fig-card | explanation cards, factor labels | `scripts/case_studies.py` → `results/case_studies/` |
| anonymised-repo-url / repo-url | code + checkpoints | anonymous.4open.science mirror for review; GitHub release for camera-ready |

Notes
* Table `tab:facts` has a "Gradient cosine" row — requires the GradCos explainer in
  `xtucker/facts.py` (being added by the coordinator).
* Table `tab:sources` ComplEx rows: S_prior = S_bias = 0 by construction (no BN) — keep "--".
* If Kelpie++ is added as a baseline, add a row to `tab:facts` and cite `barile2024kelpiepp`
  (already in refs.bib).
* Results-discussion for the fact-level table has two commented alternatives (DAR wins / Kelpie
  wins) — keep the one the data supports and delete the other.
