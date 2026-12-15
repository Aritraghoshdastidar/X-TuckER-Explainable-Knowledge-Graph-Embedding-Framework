# Novelty check (December 2026)

Method: targeted web searches (extended mode) on each claimed contribution, plus reading the
GRainsaCK paper (arXiv 2508.08815) for the current state of link-prediction explanation (LP-X).
Searches were not exhaustive (no Semantic Scholar/DBLP API crawl); before submission, repeat
queries (a)–(d) on Google Scholar restricted to 2024–2026.

## Update, 15 December 2026: two close works were missing

A second round (web searches plus 8 arXiv queries, not exhaustive, no plagiarism scan) found two papers
that the first round missed. Both are now cited, and the main claim was narrowed because of them.

* **Rossi, Firmani, Merialdo. *Knowledge Graph Embeddings or Bias Graph Embeddings? A Study of Bias in
  Link Prediction Models*.** DL4KG@ISWC 2021, CEUR Vol-3034. Flags individual **test predictions** that
  training statistics make easy, for example when one tail dominates a relation, and measures how
  accuracy changes without them. This is *per prediction*, so "nobody shows it per prediction" was
  wrong. It looks at the data, not inside a model.
* **Safavi, Koutra. *CoDEx: A Comprehensive Knowledge Graph Completion Benchmark*.** EMNLP 2020,
  pp. 8328–8350. Introduces the **frequency baseline** (rank tails by count with the relation) and shows
  that it is competitive for many FB15k-237 relations.

* **Akrami et al. *Realistic Re-evaluation of Knowledge Graph Completion Methods*.** SIGMOD 2020. Finds
  "Cartesian product" relations in FB15k, which hold for every subject-object combination, and gives
  three examples in FB15k-237. Also cited now.

Checked and not close: Schwertmann et al. 2023 (Findings of EACL, *Model-Agnostic Bias Measurement in
Link Prediction*) is about social bias, judged from search summaries only because the PDF could not be
opened. Removing context at inference time to expose a prior is known in scene-graph generation (Tang et
al., CVPR 2020, total direct effect), in another domain and without an exact decomposition.

**Consequences.**
* Not new: that the benchmarks are frequency-biased, or that counting is a strong baseline.
* Still new as far as we found: isolating the entity-independent part of a *trained, deployed* model
  exactly, measuring how closely it tracks those counts, and finding for which answers it does not.
* The comparison with counting was then run. Counting predicts head invariance slightly *better* than
  the decomposition on FB15k-237, and the paper says so.
* DAR picks the same top fact as gradient cosine for 77 (FB) and 96 (WN) of 100 predictions. It is
  reported as a side result.

The notes below are from the first round. Where they call the per-prediction signal "novel", read them
with this update.

## Bottom line (first round)

* **No prior work found** that decomposes the *deployed* (eval-mode, BatchNorm-including) logit
  of TuckER or any Tucker-family KGE exactly, or that splits it into head-specific / relation→tail
  prior / tail-popularity terms. Searches for TuckER explainability returned only the original
  TuckER paper and this project's own v1 repository.
* The **mathematics** is elementary (multilinearity + BN being affine at inference). Reviewers
  may call it "obvious in hindsight". The paper must therefore sell (i) the *consequences*
  (head reliance / prior-supported predictions, the tautology of logit-deletion, gradient
  methods coinciding, one explainer for the family) and (ii) the *empirical findings*, not the
  algebra.
* **Biggest overlap risk: DAR.** It is a re-weighted gradient-similarity / TracIn score on the
  head embedding. Bhardwaj et al. (EMNLP 2021) already use gradient similarity (dot and cosine)
  and influence functions to pick influential training triples of KGEs. DAR must be presented as
  "decomposition-aligned re-weighting of gradient similarity", compared against GradCos and
  TracIn directly (done in the plan), and **not** claimed as a fundamentally new class of method.
  If DAR does not beat these baselines under retraining, reposition the fact-level part as an
  evaluation finding ("which cheap scorer is most faithful, and when can any of them work —
  head reliance") rather than a method contribution.

## Contribution-by-contribution

### C1. Exact decomposition of the deployed logit incl. BN, three sources
Closest prior work:
* Balažević, Allen, Hospedales. *TuckER: Tensor Factorization for Knowledge Graph Completion*.
  EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1522/ — interprets the core as a pool of
  "prototype relation matrices"; no attribution, BN not analysed.
* Feature-attribution theory: Ancona et al., ICLR 2018 (gradient methods coincide for linear
  models); Sundararajan et al., ICML 2017 (IG completeness). Known facts, which we instantiate.
* BN handling in attribution: Hui & Binder, *BatchNorm Decomposition for Deep Neural Network
  Interpretation*, IWANN 2019 (LNCS), https://doi.org/10.1007/978-3-030-20518-8_24 — LRP rules
  for BN; reports that naive LRP rules perform poorly with BN and that the BN bias matters.
  Folding inference-time BN into an affine map is standard engineering (quantisation/inference
  literature), not novel in itself.
* DINE (arXiv 2310.01162) — per-dimension interpretability of *node* embeddings (DeepWalk etc.)
  via dimension removal; different model class, approximate.
Difference: we give an exact, complete decomposition of the KGE logit that the model actually
ranks with, keep BN's *offset* terms as separate interpretable sources (prior, popularity), and
verify exactness on full test sets. Novel as an application/analysis; not novel as algebra.

### C2. One explainer for the whole Tucker family
* TuckER paper (above) already shows DistMult/ComplEx/RESCAL/SimplE are TuckER with constrained
  cores. **Not novel as a theoretical statement** — we cite it and claim only the concrete,
  verified implementation (explicit ComplEx core, tested) and its use for explanation.

### C3. Head reliance / prior-supported predictions (popularity made visible per prediction)
* Mohamed, Parambath, Kaoudi, Aboulnaga. *Popularity Agnostic Evaluation of Knowledge Graph
  Embeddings*. UAI 2020, PMLR 124. https://proceedings.mlr.press/v124/mohamed20a.html — metrics
  are biased towards popular entities; performance degrades with popularity. Dataset level.
* Arduini et al. *Adversarial Learning for Debiasing Knowledge Graph Embeddings*. MLG 2020,
  arXiv 2006.16309 — KGE accuracy correlates positively with node degree. Dataset level.
* Shomer, Jin, Wang, Tang. *Toward Degree Bias in Embedding-Based Knowledge Graph Completion*.
  WWW 2023, https://arxiv.org/abs/2302.05044 — tail–relation degree drives performance (uses
  TuckER and ConvE on FB15k-237); proposes KG-Mixup augmentation. Dataset level.
Difference: these show popularity/degree bias in aggregate. We expose it **per prediction and
exactly** (S_bias = tail popularity term, S_prior = relation→tail prior), turn it into a
user-facing honesty signal, and test whether it predicts when fact-based explanations can be
necessary. Our S_prior is conceptually close to Shomer et al.'s tail–relation degree — cite and
(ideally) report the correlation between S_prior and tail–relation degree as validation.
No prior *exact, model-side* version found. **Still the main selling point, but see the update above:
Rossi et al. 2021 already flag individual test predictions from data statistics.**

### C4. DAR (training-fact explanations)
* Bhardwaj, Kelleher, Costabello, O'Sullivan. *Adversarial Attacks on Knowledge Graph Embeddings
  via Instance Attribution Methods*. EMNLP 2021, pp. 8225–8239,
  https://aclanthology.org/2021.emnlp-main.648 — instance similarity, gradient similarity
  (dot/cos), influence functions to find influential training triples. **Closest; overlap.**
* Pruthi et al. TracIn, NeurIPS 2020; Koh & Liang, ICML 2017; Yeh et al., NeurIPS 2018.
* Lawrence, Sztyler, Niepert. Gradient Rollback, AAAI 2021, arXiv 2010.05516.
* Pezeshkpour, Tian, Singh. CRIAGE, NAACL 2019.
* Rossi et al. Kelpie, SIGMOD 2022; Barile, d'Amato, Fanizzi. Kelpie++ (levelwise filtering +
  graph summarisation), ESWC 2024, LNCS 14664, pp. 180–198,
  https://doi.org/10.1007/978-3-031-60626-7_10.
* Janik & Costabello, influential examples, arXiv 2212.02651; Baltatzis & Costabello, KGEx
  (surrogates via subgraph sampling + distillation), LoG 2023, PMLR 231,
  https://proceedings.mlr.press/v231/baltatzis24a.html.
Difference: DAR re-weights gradient similarity by (a0·e_h)², i.e. by how much the head uses each
latent dimension, as dictated by the exact decomposition. Incremental. Kelpie++ is the stronger
modern baseline; if time allows, add it (its code is in GRainsaCK/PyKEEN, which may not support
our BN-TuckER directly — note in limitations otherwise).

### C5. Exact contrastive ("why t rather than t'") explanations
* No KG-link-prediction work found that gives contrastive explanations against a foil tail.
  Related: counterfactual/additive-counterfactual LP explanations (Kelpie sufficient mode;
  Zellinger et al., *Counterfactual Reasoning with KGEs*, EACL 2024; Lonardi et al.,
  arXiv 2507.22951, discussing additive counterfactuals); contrastive XAI in general (Miller
  2019; van der Waa et al., *Contrastive Explanations with Local Foil Trees*, arXiv 1806.07470).
Difference: exact margin decomposition against the runner-up. Small but clean novelty;
human-centred hook (Miller's contrastive principle).

### C6. Logit-deletion tautology; gradient methods coincide; rank-flip evaluation
* Deletion/insertion (Petsiuk et al., RISE, BMVC 2018), ROAR (Hooker et al., NeurIPS 2019);
  equivalence of gradient methods for linear models (Ancona et al., ICLR 2018).
Difference: the specific observation for Tucker-family KGEs (linear in the core at inference ⇒
deletion tautological; Grad×Input/IG on probability = positive multiples of C) is not found in
prior work but follows from known results. Present as a methodological caution, not a headline.

### Evaluation landscape (positioning)
* LP-DIXIT (Barile et al., WWW 2025, doi 10.1145/3696410.3714667): LLM-simulated forward
  simulatability; found single-fact explanations most effective → supports our k=1 cards.
* GRainsaCK (arXiv 2508.08815, 2025): benchmarking library on PyKEEN implementing CRIAGE, DP,
  Kelpie, Kelpie++ with LP-DIXIT evaluation. Its evaluation is not retraining-based. Running our
  explanations through LP-DIXIT would be an inexpensive "user-proxy" study and would partially
  address the no-user-study limitation — recommended if time allows (requires an LLM).
* Other recent LP-X: eXpath (rules, arXiv 2412.04846), KGExplainer (Ma et al. 2024), KE-X (KBS
  2023), GEnI (Neurocomputing 2023), LinkLogic (arXiv 2406.00855), KGEPrisma (arXiv 2406.01759),
  CQD-SHAP (complex queries, arXiv 2510.15623). None exact; none on Tucker-family structure.

## Things that could not be verified
* An unrelated-looking Springer 2024 chapter "Additive Counterfactuals for Explaining Link
  Predictions on Knowledge Graphs" (link.springer.com/chapter/10.1007/978-3-031-77792-9_21)
  appeared in one search but its authors/venue could not be confirmed — not cited.
* Betz et al. IJCAI 2022 title/authors taken from memory + DOI seen in GRainsaCK; re-check.
* Janik & Costabello title and Arduini et al. full author list — re-check on arXiv.
