# X-TuckER v2: research dossier for writing the paper

This file is the single briefing document for whoever writes or revises the paper. It covers:

- what the project claims;
- why it matters;
- how every number was produced;
- what is and is not new;
- what reviewers are likely to attack;
- what is still left before submission.

Every number below comes from a file in `results/`, and every number in the paper comes from
`paper/generated/numbers.tex`, which `scripts/make_tables.py` writes. Do not type numbers into the
paper by hand. Section 13 shows how to change a number properly.

* **Draft (primary):** [paper/ieee/main.tex](paper/ieee/main.tex). IJCNN 2027 format, IEEE two-column.
* **Tables, figures and number macros:** [paper/generated/](paper/generated/).
* **Bibliography:** [paper/refs.bib](paper/refs.bib).
* **Novelty search notes:** [paper/NOVELTY.md](paper/NOVELTY.md).
* **Venue rules:** [paper/VENUE_NOTES.md](paper/VENUE_NOTES.md).
* **Reproducing everything:**
  - [REPRODUCE.md](REPRODUCE.md);
  - [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb) (the whole project, resumable, Colab-ready);
  - [notebooks/verify_results.ipynb](notebooks/verify_results.ipynb) (320 independent checks of every claim).
* `paper/main.tex` is an older Springer LNCS draft for the SAI conferences. It is git-ignored and
  lags behind. The IEEE draft is the one to work on.

---

## 0. Status (15 December 2026)

> **The main message changed on 15 December. Read this first if you used an earlier version.**
>
> | Earlier claim | Now |
> |---|---|
> | "About half of the predictions are not about the entity" | The *prior suffices* for them. The model may still use the entity, whose evidence can point to the same answer. |
> | The prior-supported label is the discovery | The finding is that the models' entity-independent part **tracks how often each answer occurs with the relation in training**. A plain counting baseline shows most of the same effect. |
> | "Retraining confirms the signal: 0 of 39 flips" | **Withdrawn.** Random removal also flips 0 of 39, and those predictions are won by larger margins. See §7.3. |
> | "DAR matches Kelpie at 700× lower cost" | True of gradient cosine too, which is as fast and picks the same top fact in 77 of 100 cases. DAR is a side result. |
> | Two datasets | Three: CoDEx-M was added to test whether the effect extends beyond FB15k-237. |

What exists:

- 9 trained models (3 datasets × 3 models) and 2 base models for retraining;
- source analysis, head invariance and the counting baseline on every correct top-1 test prediction;
- dimension-level deletion for the three TuckER models;
- 28 full retrains for fact-level necessity, with a margin-matched re-analysis;
- the proxy evaluation and the case studies.

`verify_results.ipynb` re-derives the paper's claims with independent code and passes all 320
checks; the 38 unit tests pass. Section 12 lists what is left before submission.

---

## 1. The pitch

**Working title:** *How Much of a Knowledge Graph Embedding Is a Frequency Table? Exact Explanations
for the Tucker Family.*

**The finding in one sentence:** an exact tool shows that these models often reproduce
relation–answer frequencies.

Knowledge-graph embedding (KGE) models predict missing facts `(h, r, ?)`. Simple statistics are
known to solve part of the benchmarks: Rossi et al. (2021) flag test facts that frequency alone
makes easy, and the CoDEx authors (Safavi & Koutra, 2020) show that counting answers per relation
is a strong baseline on FB15k-237. Those studies describe the **data**. They do not say whether a
trained model actually contains such a table, or which of its predictions rest on it.

We can look inside, because for the **Tucker family** (TuckER, DistMult, ComplEx) the model *as
deployed* is multi-affine. At test time dropout is off and BatchNorm uses frozen statistics, so it
is an affine map. The logit splits **exactly** into three parts:

* **S_head:** evidence specific to the queried entity `h`;
* **S_prior:** a relation→answer prior that ignores `h`;
* **S_bias:** a per-answer offset that ignores both `h` and `r`.

So we can switch off the head's part of a trained model and see what remains.

**What we find on FB15k-237 (TuckER):**

* 45% of the correct top-1 answers stay first without the head's part ("prior-supported").
* What remains tracks training counts. The margin of the correct answer under the prior and under
  the counts correlate at 0.88 (0.95 and 0.91 for DistMult and ComplEx).
* Counting alone already puts 56% of the model's correct answers first. It also predicts which
  answers stay the same for other heads slightly **better** than our decomposition does (AUC 0.96
  against 0.93).
* The decomposition still adds something counts cannot give: evidence about the *model*. For 23% of
  the correct answers that are the most frequent choice, the model's own prior does **not** suffice.
* On CoDEx-M, a Wikidata graph, the effect recurs at a smaller size: 18% for TuckER and up to 25%
  across the three models. It sits in a few relations, such as citizenship, language and occupation.
* On WN18RR the effect is absent: 0–2% of the answers are prior-supported.

**Why an XAI audience should care.** If the general pattern suffices for an answer, listing facts
about the entity as "the reason" can mislead. An explanation should show this, and exactness means
that the statement is about the model and not about the explainer.

Two smaller contributions remain: exact contrastive explanations ("why t rather than t′"), and the
consequences for evaluation (logit-deletion tests are tautological for exact attributions; IG and
Grad×Input reduce to the exact attribution).

---

## 2. Problem and motivation (for the Introduction)

* KGs are incomplete. KGE models fill the gaps and feed search, recommendation and biomedical
  curation. A curator who accepts a predicted drug–disease link turns a prediction into a
  decision.
* Users need three answers, following Miller 2019 and the Liao et al. 2020 XAI question bank:
  1. why this answer;
  2. why this answer rather than another one (the contrastive question);
  3. whether the model would have given the same answer without the entity they asked about.
* Existing KGE explainers approximate the model:
  - CRIAGE (influence functions);
  - Bhardwaj et al. 2021 (gradient and instance similarity);
  - Kelpie and Kelpie++ (post-trained mimic entities);
  - KGEx (surrogates);
  - generic IG, SHAP and LIME.

  Approximations can fail silently (Adebayo et al. 2018, sanity checks).
* Popularity, degree and frequency effects in KGE are known from the outside:
  - in aggregate: Mohamed et al. UAI 2020, Arduini et al. 2020, Shomer et al. WWW 2023;
  - per test fact, from data statistics: Rossi et al. 2021;
  - as a baseline: Safavi & Koutra 2020 (CoDEx).

  We found no work that reads the effect off the trained model itself, prediction by prediction.
* Key idea: for the Tucker family no approximation is needed. The model is its own zero-error
  additive surrogate.

---

## 3. Background the reader needs

### 3.1 TuckER

The entity embedding is `e ∈ R^{d_e}`. The relation embedding is `w_r ∈ R^{d_r}`. The core tensor
is `G ∈ R^{d_r × d_e × d_e}`, indexed `(p, a, b)` = (relation factor, head factor, tail factor).

```
W_r = Σ_p w_r[p] · G[p]                       (a d_e × d_e matrix)
logit ℓ(h,r,t) = < BN1( BN0(e_h)^T W_r ), e_t >
p(t | h,r) = σ(ℓ)
```

Training uses 1-N scoring (all tails at once), binary cross-entropy, label smoothing,
reciprocal relations (`(t, r⁻¹, h)` added for every `(h, r, t)`), dropout and two BatchNorm layers.
BN0 acts on the head embedding and BN1 on the projected vector.

### 3.2 Eval-mode BatchNorm is affine

At test time `BN(z) = γ (z − μ)/√(v + ε) + β`, where μ and v are the frozen running statistics. So:

```
BN_i(z) = a_i ⊙ z + c_i,   a_i = γ_i / √(v_i + ε),   c_i = β_i − a_i ⊙ μ_i
```

The offsets `c_0` and `c_1` do not depend on the input. They are the origin of the two
entity-independent sources.

### 3.3 The Tucker family

From Balažević et al. 2019: without BN and with `d_r = d_e`:

* **DistMult** is TuckER with the super-diagonal core `G[p,a,b] = 1[p=a=b]`.
* **ComplEx** on `[Re; Im] ∈ R^{2k}` is TuckER with the core
  `G[i,i,i] = G[i,k+i,k+i] = G[k+i,i,k+i] = 1` and `G[k+i,k+i,i] = −1`.

This statement is **not new** and must be cited. What we add is a verified implementation of it
used for explanation: the explicit ComplEx core, which is tested.

---

## 4. Method (all formulas, as in Sect. III of the draft)

Code: [xtucker/decomposition.py](xtucker/decomposition.py) (`ExactExplainer`) and
[xtucker/models.py](xtucker/models.py) (`TuckerFamily`, which has the folded-BN path).

### 4.1 Exact three-source decomposition (Proposition 1)

Let `x_h = a_0 ⊙ e_h + c_0` and `ẽ_t = a_1 ⊙ e_t`, and define the per-interaction contribution

```
C[p,a,b] = G[p,a,b] · w_r[p] · x_h[a] · ẽ_t[b]
```

Then

```
ℓ = Σ_{p,a,b} G w_r[p] (a_0⊙e_h)[a] ẽ_t[b]   ← S_head
  + Σ_{p,a,b} G w_r[p] c_0[a]       ẽ_t[b]   ← S_prior  (independent of h)
  + c_1ᵀ e_t                                  ← S_bias   (independent of h and r)
  = Σ C + S_bias
```

*Proof:* `(x_hᵀ W_r)_b = Σ_{a,p} x_h[a] w_r[p] G[p,a,b]`, so `ℓ = Σ_b (a_1[b] u_b + c_1[b]) e_t[b]`.
Expanding `x_h` gives the result.

Marginalising `C` over any two modes gives exact attributions to relation, head or tail latent
factors.

**Exactness verified:**

- max |ℓ − decomposition| = **1.5e-5**, in float32, over all **67,822** reciprocal test queries
  for all 9 models;
- float64 unit tests agree to 1e-10 (`tests/test_decomposition.py`);
- one full explanation costs one forward pass.

### 4.2 Reference choice

The split between S_head and S_prior is relative to a *reference head*. Zero is used above, but
any reference `ē` is equally exact: replace `e_h` by `e_h − ē`, and `c_0` by `a_0⊙ē + c_0`.

* **The paper default is `ē` = mean entity embedding** (`reference="entity_mean"`). Then S_head is
  "the evidence that distinguishes h from an average entity".
* Why this matters: ComplEx has no BN, so with the zero reference S_prior ≡ 0. Any
  entity-independent knowledge it has learned is hidden in S_head, carried by the component that
  all entity embeddings share.
* The magnitude split moves with the reference. That is why the claims rest on **ranking tests**
  (prior-supported) and on a **reference-free test** (head invariance, §4.6). The zero reference is
  reported as a robustness check:

  | | prior-supported | agreement with head invariance |
  |---|---|---|
  | FB TuckER, mean-entity reference | 45% | 85% |
  | FB TuckER, zero reference | 51% | 86% |

### 4.3 Exact contrast (Proposition 2)

For a foil `t′` (by default the runner-up):

```
ℓ(h,r,t) − ℓ(h,r,t′) = Σ (C^t − C^{t′}) + c_1ᵀ(e_t − e_{t′})
```

The same three-way split applies. This answers Miller's contrastive question "why t rather than
t′" exactly.

### 4.4 Centred sources and head reliance ρ

Raw magnitudes are misleading. S_bias is a large negative offset that is almost constant across
answers: on FB15k-237 its mean is −9.0 with s.d. 0.24 across entities. It inflates the logit but
does not move the ranking.

Every source is linear in `e_t`, so replacing `e_t` by `e_t − ē` removes each source's per-query
constant exactly and leaves the ranking unchanged. Head reliance is defined on these **centred**
sources:

```
ρ = |S_head^c| / (|S_head^c| + |S_prior^c| + |S_bias^c|)
```

### 4.5 Prior-supported

A correct top-1 prediction is **prior-supported** if `t` is still filtered top-1 when the head is
replaced by the reference, that is `x_h := a_0⊙ē + c_0`. This means the model would give the same
answer for an average entity. Ties count against `t` (the check is `L0 >= L0[t]`).

**It does not mean that the model ignored `h`.** The head's own evidence may support the same answer.
Write "the prior suffices", never "the prediction is not about the entity".

### 4.6 Head invariance (reference-free)

This test uses the unmodified model and no reference. For each top-1 prediction `(h, r, t)`:

- draw 100 random other heads `h′` of relation `r` from the training set;
- measure the fraction for which `(h′, r, ?)` is answered with the same `t`.

Filtering uses the true tails of the original `(h, r)`, and ties count against `t`. The draws use
`np.random.default_rng(0)` and can be replayed exactly. Code:
[scripts/head_invariance.py](scripts/head_invariance.py).

### 4.6b Counting baseline

Code: [scripts/frequency_baseline.py](scripts/frequency_baseline.py) and
[scripts/prior_vs_counts.py](scripts/prior_vs_counts.py).

* For a query `(h, r, ?)`, rank the candidate tails by `n(·, r, t)`, the number of training facts
  with relation `r` and tail `t`. Use the same filter, and count ties against `t`. This is the
  frequency baseline of the CoDEx paper. Its MRR is 0.230 on FB15k-237; the CoDEx paper reports
  0.236, with a different tie rule.
* **Count margin** of an answer: `log(1 + n(t)) − log(1 + best other candidate)`. It is compared
  with the model's **prior margin**: the same difference on `S_prior + S_bias`.
* **AUC for predicting invariance:** how well each margin separates answers that stay the same for
  most other heads from those that do not.
* **Prior against the counts, per relation:** does the prior rank tails seen with `r` above unseen
  ones (AUC), does it order the seen ones by count (Spearman), and is its first answer the most
  frequent one?

### 4.7 Consequences for evaluation

* **Logit-deletion is tautological.** In eval mode the logit is linear in `G`, so zeroing a set `M`
  of core entries lowers the target logit by exactly `Σ_M C`. A logit-drop deletion curve is
  therefore maximised by the top entries of `C` *by construction*. Deletion still changes the
  logits of *competing* tails, so whether the prediction **flips** (loses rank 1) remains a
  meaningful test.
* **Gradient methods coincide with C:**
  - Grad×Input on `σ(ℓ)` = `σ′(ℓ) C`;
  - IG with a zero-core baseline = `C · (σ(ℓ) − σ(S_bias)) / (ℓ − S_bias)`.

  Both are positive multiples of `C`, so they select the same entries. This was checked against
  autograd IG on 5 FB and 50 WN queries: relative error ≤ 7e-4, cosine 1.00. In the deletion test
  they select the same entries as exact `C` on >99.8% of queries (lowest: IG on CoDEx-M, 99.85%).
* The contribution is therefore not a new gradient rule. It is choosing the right variables (the BN
  outputs), the right output (the logit, which sets the ranking) and keeping the BN offset terms.
* **"Legacy" attribution bug (footnote).** The v1 repository reshaped TuckER's relation-first core
  to head-first without permuting axes. When `d_r = d_e` this silently explains a different
  function. It is kept as a baseline ("Legacy |C|"), and it performs at the random floor.

### 4.8 DAR, Decomposition-Aligned Relevance (training-fact explanations)

Latent factors mean nothing to users; facts do. Code:
[xtucker/facts.py](xtucker/facts.py).

* Define `g_q = W_r ẽ_t`. The exact per-dimension head contribution of the query is
  `α_q = (a_0⊙e_h) ⊙ g_q`.
* A training fact `f = (h, r′, x)` gets `α_f` in the same way, with `g_f = W_{r′} ẽ_x`.
* **DAR(f) = cos(α_q, α_f).** Three variants were considered: dot, cos and loss-weighted. The
  cosine variant was chosen on **validation** data for both datasets, as shown below.
* Since `∇_{e_h} ℓ = a_0 ⊙ g`, we get `α = e_h ⊙ ∇_{e_h} ℓ`. DAR is therefore gradient-cosine
  attribution (Bhardwaj et al. 2021) **restricted to e_h, with each dimension re-weighted by the
  head's own embedding value**. The dot variant is TracIn on e_h without the loss weight,
  re-weighted by e_h².
* **Present DAR as a small variant of gradient cosine and a side result.** It picks the same top
  fact as gradient cosine for 77 of 100 predictions on FB15k-237 and 96 of 100 on WN18RR, at the
  same cost. See §5 and §7.3.

Validation proxy used to pick the variant (`results/facts/*_proxy_valid.json`), flip rate at k=3:

| | DAR-cos | DAR-dot | DAR-loss-weighted |
|---|---|---|---|
| FB15k-237 | **0.236** | 0.208 | 0.174 |
| WN18RR | **0.618** | 0.518 | 0.487 |

---

## 5. Novelty and related work

Detailed search notes, with links, are in [paper/NOVELTY.md](paper/NOVELTY.md). The search was done
in December 2026 (extended on 15 December) and was targeted rather than exhaustive. It is not a
plagiarism scan. **Re-run the Google Scholar queries for 2024–2026 just before submitting.**

| # | Contribution | Closest prior work | What is new | Strength |
|---|---|---|---|---|
| C1 | Exact decomposition of the *deployed* logit including both BN layers, into head / prior / offset sources | TuckER (Balažević 2019: core as prototype relation matrices, no attribution); BN-LRP (Hui & Binder 2019); folding BN into an affine map is standard engineering | Exact, complete, verified on all test queries; keeps BN offsets as separate interpretable sources. **New as an analysis; elementary as algebra** | medium |
| C2 | One explainer for the family | TuckER paper already shows DistMult and ComplEx are constrained-core TuckER | Only the concrete verified implementation and its use for explanation | low (do not oversell) |
| C3 | **The trained model's entity-independent part tracks relation–answer frequencies, shown per prediction from inside the model** | **Rossi, Firmani & Merialdo 2021** flag test predictions that data statistics make easy; **Safavi & Koutra 2020 (CoDEx)** introduce the frequency baseline and show it is strong on FB15k-237; aggregate popularity and degree bias: Mohamed 2020, Arduini 2020, Shomer 2023 | Those works measure the *data*. We isolate the corresponding part of the *model* exactly, compare it with the counts, and find where the two disagree (23% of frequency-top correct answers are head-reliant) | **medium–high: the main selling point. Never claim that frequency bias itself is new** |
| C4 | DAR | Bhardwaj 2021 (gradient similarity, dot and cosine, for KGE); TracIn; Kelpie / Kelpie++; CRIAGE; Gradient Rollback | Re-weighting by the head's use of each dimension. **Nearly the same as gradient cosine in practice** | low: side result |
| C5 | Exact contrastive explanations | None found for KG link prediction; contrastive XAI in general (Miller 2019; van der Waa 2018); counterfactual LP (Kelpie sufficient mode; Zellinger 2024) | An exact margin decomposition against the runner-up | medium (clean, small) |
| C6 | Evaluation consequences: logit deletion is tautological, gradient methods coincide, rank-flip and retraining-invariant evaluation | Ancona 2018 (gradient methods coincide for linear models); ROAR; RISE deletion | The specific observation for Tucker-family KGEs, and a removal-invariant retraining protocol with noise-floor controls | medium (methodological caution) |

**Bottom line for the writer:**

- Lead with **C3**: the finding, obtained with an exact tool. The close match with counting is the
  *evidence*, not an embarrassment.
- Akrami et al. 2020 (SIGMOD) is cited too: some benchmark relations hold for every subject, so the
  subject hardly matters.
- Cite Rossi 2021 and CoDEx 2020 in the introduction, and say plainly what each already showed.
- Present C1 as the enabling tool: "exact, so the findings are about the model, not the explainer".
- Present C4 in one paragraph, always with gradient cosine beside it.
- Expect a reviewer to say "the algebra is obvious in hindsight". The answer is the empirical finding.

Other recent link-prediction explanation work to cite in passing (all approximate, none on
Tucker-family structure):

- LP-DIXIT and GRainsaCK (Barile et al. 2025): LLM-simulated users, not retraining-based;
- KGEx (Baltatzis & Costabello 2023);
- Lonardi et al. 2025 (unifying LP explanation);
- eXpath, KGExplainer, KE-X, GEnI, LinkLogic, KGEPrisma.

The draft's Related Work section covers the cited ones. All keys are already in `refs.bib`.

---

## 6. Experimental setup

### 6.1 Data

| | entities | relations | train | valid | test | reciprocal test queries |
|---|---|---|---|---|---|---|
| FB15k-237 (Toutanova & Chen 2015) | 14,541 | 237 | 272,115 | 17,535 | 20,466 | 40,932 |
| WN18RR (Dettmers et al. 2018) | 40,943 | 11 | 86,835 | 3,034 | 3,134 | 6,268 |
| CoDEx-M (Safavi & Koutra 2020) | 17,050 | 51 | 185,584 | 10,310 | 10,311 | 20,622 |

* FB15k-237 and WN18RR splits are the ones distributed with the original TuckER code. CoDEx-M comes
  from its authors' repository. It is built from Wikidata, not Freebase.
* CoDEx-M was added on 15 December for one question: does the main finding extend beyond FB15k-237?
  It has no retraining study.
* Entity names, used only for the explanation cards, come from the KG-BERT release.
* All files are SHA-256 checked (`checksums.sha256`).
* Ranking is filtered, with reciprocal relations.

### 6.2 Models

Configuration: [xtucker/models.py](xtucker/models.py) `CONFIGS`. All models use 1-N scoring, BCE,
label smoothing 0.1 and batch size 128.

| Data | Model | d_e / d_r | BN | lr / decay | dropout (in / h1 / h2) | epochs |
|---|---|---|---|---|---|---|
| FB, CoDEx-M | TuckER | 200 / 200 | yes | 5e-4 / 1.0 | 0.3 / 0.4 / 0.5 | 500 |
| WN | TuckER | 200 / **30** | yes | 3e-3 / 1.0 | 0.2 / 0.2 / 0.3 | 500 |
| all three | DistMult | 200 / 200 | yes | 3e-3 / 0.995 | 0.2 / 0 / 0.3 | 300 |
| all three | ComplEx | 200 (100 complex) | **no** | 3e-3 / 0.995 | 0.2 / 0 / 0.3 | 300 |

**CoDEx-M uses the FB15k-237 configurations unchanged.** They were fixed before training and not
tuned, so its link-prediction numbers are not comparable with tuned results (§6.2 table).

For FB15k-237 and WN18RR the original TuckER hyper-parameters are used. Because `d_r = 30 ≠ d_e` on WN,
the unequal case is covered. DistMult with BN and ComplEx without BN together cover both the BN and
the no-BN paths.

**Link prediction and exactness** (Table I, `tab_lp.tex`):

| Data | Model | MRR | H@1 | H@3 | H@10 | max decomposition error |
|---|---|---|---|---|---|---|
| FB15k-237 | TuckER | 0.354 | 0.260 | 0.389 | 0.539 | 7.6e-06 |
|  | DistMult (BN) | 0.332 | 0.242 | 0.366 | 0.512 | 8.6e-06 |
|  | ComplEx | 0.300 | 0.216 | 0.330 | 0.468 | 1.1e-05 |
| WN18RR | TuckER | 0.460 | 0.431 | 0.471 | 0.515 | 1.1e-05 |
|  | DistMult (BN) | 0.442 | 0.409 | 0.455 | 0.505 | 1.0e-05 |
|  | ComplEx | 0.401 | 0.365 | 0.418 | 0.473 | 1.5e-05 |
| CoDEx-M | TuckER | 0.306 | 0.232 | 0.336 | 0.448 | 8.6e-06 |
|  | DistMult (BN) | 0.330 | 0.258 | 0.362 | 0.466 | 8.6e-06 |
|  | ComplEx | 0.301 | 0.233 | 0.328 | 0.432 | 1.1e-05 |

The original TuckER paper reports MRR 0.358 on FB and 0.470 on WN. Our numbers are close: one
seed, our own training loop. A reviewer may ask; the answer is "same hyper-parameters, single
seed, within 0.01".

For CoDEx-M, the CoDEx authors report MRR 0.328 (TuckER) and 0.337 (ComplEx) after a
hyper-parameter search. Ours are 0.306 and 0.301 because nothing was tuned. The finding could depend on
how well a model is trained, so say "untuned" wherever these numbers appear.

### 6.3 Dimension-level deletion

Code: [scripts/dimension_eval.py](scripts/dimension_eval.py). Output: `results/dim/*/summary.json`
and `records.jsonl`.

* Covers every test query that TuckER ranks first: **10,637** on FB, **2,701** on WN
  and 4,793 on CoDEx-M. The paper's Table III shows FB and WN; on CoDEx-M the order is the same (at 10³
  entries: contrastive 77.9%, exact C 62.7%, random 0.1%).
* Each method picks the top-k core entries, with k ∈ {10, …, 10⁵}. These are zeroed, all tails are
  rescored, and flips are recorded.
* Methods:
  - exact C;
  - |C|;
  - exact contrastive (runner-up foil);
  - Grad×Input and IG;
  - |G| magnitude and |w_r G| magnitude;
  - legacy |C|;
  - random.
* Statistics: bootstrap 95% confidence intervals; Wilcoxon on normalised deletion AUC; McNemar on
  flips; Holm correction.

### 6.4 Fact-level necessity by full retraining (the expensive part)

Code: [scripts/necessity_retrain.py](scripts/necessity_retrain.py). Output:
`results/necessity/{fb15k237,wn18rr}/`. This follows the Kelpie protocol (Rossi et al. 2022).

1. **M0**: TuckER trained for 200 epochs with seed 0 on the full training set
   (`*_tucker_ret_e200.pth`). Test MRR is 0.342 on FB and 0.450 on WN. The reduced budget is what
   makes 14 retrains per dataset affordable.
2. Sample **100** test predictions that M0 ranks first (filtered).
3. Each method returns its top-k training facts that contain the head, for **k ∈ {1, 3}**.
4. For each (method, k), the **union** of all explanation facts over the 100 predictions is
   removed, together with their reciprocals. A model is retrained **from scratch with the same
   seed and budget**, and each explained prediction is re-ranked. A prediction "flips" if it loses
   rank 1.
5. **Removal-invariant training order (crucial).** Retraining is chaotic, so a removal must not
   change the minibatch order. Minibatches are formed over the `(head, relation)` keys of the
   **full** training set in a fixed seeded order. A removal only changes the targets, and keys left
   with no tails get zero weight. As a result, full-data training is bit-identical to M0, and the
   same-seed control flips **0/100**.
6. Controls:
   - **Random** removal of the same number of head facts: the noise floor caused by perturbing
     training at all;
   - **other seed** with nothing removed: an upper bound on seed noise;
   - **same seed** with nothing removed: 0 flips, which shows determinism.
7. Statistics:
   - paired exact McNemar of each method vs Random, Holm-corrected, marked † in the table;
   - pairwise McNemar of DAR vs each method;
   - bootstrap 95% CIs.
8. Baselines:
   * **Kelpie**, re-implemented for TuckER with a 20-fact topological pre-filter and mimic-vs-mimic
     comparison as in the paper. Deviations, which must be stated:
     - mimics are post-trained with full-batch Adam on the head's facts only;
     - the builder is greedy with a fixed k, not variable-length with a relevance threshold.

     Kelpie++ was not run.
   * **CRIAGE** on e_h. It uses the exact Hessian of the positive-fact loss, which is quadratic in
     e_h up to the sigmoid.
   * **TracIn** on e_h.
   * **Gradient cosine** (Bhardwaj et al. 2021).
   * **Random**.

### 6.5 Post-training proxy (500 predictions)

Code: [scripts/fact_proxy_eval.py](scripts/fact_proxy_eval.py).

- Remove the explanation facts, post-train only the head embedding, and check for a flip.
- It is cheap and is used for validation and selection (picking the DAR variant).
- It **shares Kelpie's mechanism and therefore favours Kelpie**, so it is a secondary result.

---

## 7. Results

The macro names in `paper/generated/numbers.tex` are given in brackets so that each number can be
traced.

### 7.1 The models often reproduce relation–answer frequencies (Table II `tab_sources.tex`, Fig. 1 `fig_frequency`)

All values are % of correct top-1 test predictions, except the AUCs. Mean-entity reference.

| Data | Model | PS | Inv. | Inv. given PS | Inv. given HR | Agree | centred head / prior / offset | Counting first | AUC cnt | AUC ours |
|---|---|---|---|---|---|---|---|---|---|---|
| FB15k-237 | TuckER | **45** | 41 | 76 | 19 | 85 | 56 / 36 / 8 | 56 | 0.96 | 0.93 |
|  | DistMult | **55** | 38 | 69 | 10 | 82 | 28 / 65 / 7 | 58 | 0.98 | 0.97 |
|  | ComplEx | **57** | 43 | 71 | 16 | 81 | 38 / 62 / – | 64 | 0.97 | 0.95 |
| WN18RR | TuckER | **0** | 0 | – | 1 | 100 | 95 / 0 / 4 | 2 | – | – |
|  | DistMult | **2** | 0 | 28 | 0 | 98 | 94 / 4 / 2 | 2 | – | – |
|  | ComplEx | **0** | 0 | 28 | 0 | 100 | 96 / 4 / – | 1 | – | – |
| CoDEx-M | TuckER | **18** | 5 | 41 | 8 | 85 | 65 / 19 / 16 | 24 | 0.95 | 0.87 |
|  | DistMult | **23** | 5 | 37 | 5 | 82 | 46 / 41 / 13 | 25 | 0.96 | 0.96 |
|  | ComplEx | **25** | 6 | 36 | 6 | 81 | 54 / 46 / – | 27 | 0.96 | 0.95 |

Column meanings:

- **PS**: prior-supported. The entity-independent terms suffice for the answer.
- **Inv.**: same answer for more than half of 100 random other heads.
- **Inv. given PS / HR**: mean share of other heads that get the same answer.
- **Agree**: agreement between the PS label and the Inv. label.
- **Counting first**: the answer is also the first choice of the counting baseline.
- **AUC cnt / ours**: how well the margin under the counts, or under the model's entity-independent
  terms, predicts Inv. Omitted with fewer than 30 invariant predictions.
- "–" marks an empty stratum, or ComplEx, which has no offset.
- At most 36 predictions per model (0.4%), whose relation has no other training head, are excluded,
  because the invariance test is undefined for them.

**The argument, step by step (FB15k-237, TuckER unless noted):**

1. *The prior often suffices.* 45% of correct top-1 answers are prior-supported
   (`fbPriorSupported`). In 41% the unmodified model gives the same answer for most other heads
   (`fbInvMajority`). The two labels agree on 85% of the predictions, and neither depends on the
   other's assumptions.
2. *The prior tracks counts.* 56% of the correct answers are also the counting baseline's first
   choice (`fbFreqTop`). On these answers the prior margin and the count margin correlate at 0.88
   (0.95 DistMult, 0.91 ComplEx).
3. *It is not a copy of the table.* Compared relation by relation over **all** entities, the prior
   separates seen from unseen answers almost perfectly (AUC 0.94–0.99), but orders the seen ones only
   moderately well (Spearman 0.53–0.70), and its first answer is the exact mode for 31–52% of
   queries. Write "tracks" or "reproduces often", **not** "is a frequency table". The title is a
   question on purpose.
4. *Counting is the stronger predictor of invariance.* AUC 0.963 for counts against 0.930 for our
   margin (95% CI of the difference [−0.036, −0.029]). Say this openly. Someone who only wants a
   warning that an answer is generic can count.
5. *What exactness adds.* It tells us what the **model** does. 23% of the frequency-top correct
   answers are head-reliant: the model's own prior does not suffice for them. They are kept for only
   50% of other heads, against 78% when the prior suffices. Counts cannot make this distinction.
6. *The models are more than counts.* Counting reaches H@1 0.170 on FB15k-237, against 0.260 for
   TuckER. Over all test queries TuckER's first new answer is the most frequent remaining one for 26%.

**Where the effect is concentrated:**

- *Relation type.* The median ρ on FB is 0.86 (1-1), 0.84 (1-N), 0.72 (N-N) and **0.27** (N-1). N-1
  relations such as *profession* and *nationality* are the least head-reliant.
- *Large relations.* Averaged over relations instead of predictions, the prior-supported share falls
  from 45% to 27% (`fbPSperRel`). State this, because a reviewer may compute it.

**Across datasets:**

* **CoDEx-M: the effect is there, but clearly weaker.**
  - 18% (TuckER), 23% (DistMult) and 25% (ComplEx) of the correct answers are prior-supported; 24–27%
    are the counting baseline's first choice. The two margins correlate at 0.80–0.84.
  - *It is concentrated.* Five relations (country of citizenship, language, occupation, instrument,
    country of origin) hold 94% of TuckER's prior-supported answers. On FB15k-237 the top five hold
    34%. Averaged over relations the share is only 5%.
  - *It is easily overruled.* Prior-supported answers are kept for 41% of other heads (76% on
    FB15k-237), and only 5–6% of the correct answers stay the same for most heads.
  - *Away from the correct answers the prior follows the counts only loosely.* For TuckER the AUC for
    seen against unseen answers is 0.71 (0.97 on FB15k-237), and the Spearman among seen answers is 0.18
    (0.58).
  - Counting beats our margin at predicting invariance here too: 0.95 against 0.87 for TuckER.
  - **How to put it:** "the effect is not specific to FB15k-237, but its size depends strongly on the
    graph". Do not write that it "generalises" without that qualification.
* **WN18RR:** the effect is absent. 0–2% of the answers are prior-supported and 1–2% are the most
  frequent choice. Lexical relations (hypernymy, derivation) admit no answer that is right for most
  heads.

**Supporting checks:**

* *Not caused by BN.* DistMult and ComplEx behave like TuckER. For ComplEx the mean-entity reference
  is essential: agreement with invariance is 57% with the zero reference (S_prior ≡ 0) and 81% with
  the mean-entity reference.
* *S_bias is not a popularity score.* It is 8% (FB) and 4% (WN) of the centred evidence. Across
  entities it is not positively related to training degree (Spearman −0.28 on FB, −0.84 on WN). Its
  raw magnitude, 56% of the raw logit mass on FB, is a calibration offset. That is why raw shares must
  never be read as importance.

### 7.2 Dimension-level deletion (Table III `tab_dims.tex`, `fig_deletion`)

Flip rate of top-1 predictions after zeroing the top core entries, with normalised deletion AUC
(† = differs from contrastive, Holm p<0.05):

| Method | FB @10³ | FB @10⁴ | FB AUC | WN @10³ | WN @10⁴ | WN AUC |
|---|---|---|---|---|---|---|
| Exact contrastive (ours) | **0.580** | **0.999** | **0.476** | **0.790** | **1.000** | **0.517** |
| Exact C (ours) | 0.433 | 0.982 | 0.466† | 0.368 | 1.000 | 0.474† |
| Exact \|C\| | 0.050 | 0.181 | 0.089† | 0.029 | 0.086 | 0.078† |
| Grad×Input / IG | same entries as exact C on >99.8% of queries | | | | | |
| \|w_r G\| magnitude | 0.005 | 0.017 | 0.008† | 0.006 | 0.021 | 0.021† |
| \|G\| magnitude | 0.003 | 0.008 | 0.004† | 0.004 | 0.012 | 0.008† |
| Legacy (axis-swapped) \|C\| | 0.006 | 0.031 | 0.019† | 0.006 | 0.018 | 0.012† |
| Random | 0.000 | 0.002 | 0.001† | 0.001 | 0.004 | 0.002† |

Messages:

1. **Contrastive is the best deletion target.** It ranks entries by what separates the answer from
   its strongest competitor, not by what raises its score.
2. Gradient methods equal C (derived, and checked against autograd).
3. **Parameter magnitude says nothing about a particular prediction**: magnitude baselines sit at
   the random floor.
4. The legacy axis-swapped bug sits at the random floor too.

An extra result not in the paper is head-level deletion: zeroing head-embedding dimensions, the
`head` block of `results/dim/*/summary.json`. Contrastive is again best, for example a 0.96 flip
rate at 50 x_h dimensions on FB. It could go into a journal version.

### 7.3 Fact-level necessity under retraining (Table IV `tab_facts.tex`)

Flips out of 100 explained top-1 predictions after removing the top-k head facts and retraining.
† marks more flips than Random at the same k (paired McNemar, Holm p<0.05).

| Method | FB k=1 | FB k=3 | WN k=1 | WN k=3 | s / explanation |
|---|---|---|---|---|---|
| Kelpie (re-impl.) | 12 | 19† | 80† | 95† | 2.820 |
| CRIAGE (head side) | 5 | 10 | 82† | 85† | 0.008 |
| TracIn (e_h) | 11 | 22† | 81† | 89† | 0.003 |
| Gradient cosine | 13 | 20† | 78† | 96† | 0.003 |
| DAR (variant of gradient cosine) | 14 | 20† | 81† | **99†** | **0.004** |
| Random (noise floor) | 7 | 9 | 23 | 58 | – |
| Other seed, nothing removed | 10 | | 5 | | – |
| Same seed, nothing removed | 0 | | 0 | | – |

* **FB15k-237:**
  - A single fact rarely matters. At k=1 no method beats Random after Holm correction.
  - At k=3, DAR, Kelpie, TracIn and GradCos flip about twice as many predictions as Random. DAR
    does not differ significantly from any of them. CRIAGE does not beat Random.
* **Cost:** gradient cosine takes about 3 ms per explanation, DAR 4 ms and Kelpie 2.8 s. Always give
  gradient cosine next to DAR, because the speed comes from using gradients, not from DAR.
* **DAR against gradient cosine:** the same top fact for 77 of 100 predictions on FB and 96 of 100 on
  WN. The re-weighting shows no visible benefit.
* **"No significant difference" is not "equivalent".** With 100 predictions, the 95% CI for DAR minus
  Kelpie on FB at k=1 is [−5, +9] flips.
* **WN18RR:**
  - Every method flips most predictions at k=1 (DAR 81, Kelpie 80, Random 23), but the test does
    not separate the methods, because of a **symmetry shortcut**.
  - 83 of the 100 explained predictions use the symmetric relation *derivationally related form*.
  - Every method's top fact is the **mirror** `(t, r, h)` of the predicted triple for 88–89 of
    them; Random picks the mirror 17 times, and on FB none of the top facts is a mirror.
  - Removing the mirror fact alone flips 74 of the 89.
  - So the explanations correctly expose the known WN18RR inverse/symmetry shortcut, where
    Dettmers et al. 2018 showed a rule-based inverse model already scores well.
  - At k=3, where the selected fact sets differ, DAR (99) beats CRIAGE (85; Holm p=0.001) and
    TracIn (89; p=0.014). It ties Kelpie (95) and GradCos (96), and is far above Random (58).
* **Stratified by prior support (FB, k=1). This is not a confirmation of the label.** Flips per
  stratum:

  | | DAR | Kelpie | Random | other seed |
  |---|---|---|---|---|
  | 39 prior-supported | 0 | 0 | **0** | 1 |
  | 61 head-reliant | 14 | 12 | 7 | 9 |

  Earlier versions said that "retraining confirms the signal". That was wrong, for two reasons:

  - *Random removal shows the same pattern,* 0 of 39 against 7 of 61. The contrast is therefore not
    about the removed facts.
  - *Prior-supported predictions are won by larger margins:* median 3.52 logits against 0.98. Margin
    alone makes them harder to flip.

  Matching 26 pairs on margin ([scripts/margin_check.py](scripts/margin_check.py)) leaves 0 against 3
  flips for DAR (Fisher p = 0.24), 0 against 5 for Kelpie (p = 0.05) and 0 against 0 for Random. That is
  suggestive at most. A real test needs many more margin-matched predictions, so new retrains at 55
  minutes each.

### 7.4 Proxy evaluation (500 test predictions; secondary)

Flip rate at k=3 on the test split (`results/facts/*_proxy_test.json`):

| | Kelpie | GradCos | DAR-cos | CRIAGE | TracIn | Random |
|---|---|---|---|---|---|---|
| FB15k-237 | **0.313** | 0.228 | 0.217 | 0.160 | 0.154 | 0.060 |
| WN18RR | 0.538 | **0.575** | 0.559 | 0.397 | 0.473 | 0.370 |

- Kelpie, GradCos and DAR are the top three on both datasets, and Random is last.
- The proxy favours Kelpie by construction (same post-training mechanism). That is why retraining
  is the primary evaluation.

### 7.5 Case studies and explanation cards (Sect. V of the draft)

Code: [scripts/case_studies.py](scripts/case_studies.py). Full cards:
[results/case_studies/fb15k237.md](results/case_studies/fb15k237.md) and `wn18rr.md`.

A card answers, in order, the questions of the XAI question bank (Liao et al. 2020):

1. what is predicted, and how confidently;
2. **would the model answer the same without this entity?** (the three-source bar plus the
   prior-support test);
3. why this answer rather than the runner-up (exact contrast);
4. supporting facts, shown **only for head-reliant predictions**, single facts first, following
   LP-DIXIT, where simulated users preferred them;
5. latent factors labelled by relations, in the expert view only.

The two worked examples in the paper use the mean-entity reference:

* **(Rocky V, *language*, ?) → English Language**, p = 0.66.
  - Centred evidence: 27% film-specific, 57% relation pattern, 16% answer offset.
  - English stays first with no information about Rocky V.
  - It is also the most frequent answer of the relation, with 1,477 training facts.
  - The card says the model would give this answer for an average entity, and does not present
    facts about Rocky V as the reason.
* **(Daniel Inouye, *legislative sessions*, ?) → 95th United States Congress**, p = 0.64.
  - 81% of the centred evidence is specific to Inouye.
  - Without that evidence the answer falls to rank 14 under the model's own prior. Counting would
    rank it 2nd, so this example is head-reliant in the model although counts alone nearly suffice.
  - The card shows DAR's top facts: his sessions in the 96th, 94th and 98th Congresses.

Honest negative: the relation labels of latent factors were mostly not semantically coherent, so
they stay in the expert view.

---

## 8. Key messages and a suggested 6-page outline

**Three sentences a reader should remember:**

1. For Tucker-family KGEs the deployed model is its own exact additive explanation, BatchNorm
   included.
2. Seen through it, the models often reproduce relation–answer frequencies: on FB15k-237 the
   entity-independent part alone suffices for 45–57% of the correct answers, and it tracks training
   counts closely.
3. Counting is therefore a baseline that any explanation or reliability signal for KGEs should be
   compared with. The exact decomposition adds which answers the model does *not* owe to that prior.

**Wording rules:**

| Write | Do not write |
|---|---|
| "the prior suffices for this answer" | "the prediction is not about the entity", "the model ignores h" |
| "tracks / often reproduces frequencies" | "is a frequency table", "memorises the counts" |
| "consistent with", "suggestive" for the stratified retraining result | "retraining confirms" |
| "gradient-based scores take milliseconds" | "DAR is 700× faster than Kelpie" on its own |
| "no significant difference" | "equivalent", "as faithful as" |
| "we found no prior work that…" | "the first" |

**Outline (current draft, IEEE, 6 pages including references):**

| Section | Content | Approx. length |
|---|---|---|
| Abstract | already written | ~230 words |
| I. Introduction | motivation, finding, 4 contributions | 0.7 p |
| II. Related Work | KGE explanation, attribution, bias | 0.3 p |
| III. Method | Props 1–3, evaluation consequences, head reliance, counting baseline, DAR | 1.4 p |
| IV. Setup | data/models, deletion, retraining protocol | 0.5 p |
| V. Results | Tables I–IV, Fig. 1 | 2.3 p |
| VI. User-facing card | Rocky V / Inouye | 0.3 p |
| VII. Limitations and Conclusion | | 0.3 p |
| References | ~35 entries | 0.6 p |

**If it is over 6 pages, cut in this order:**

1. the |G| magnitude rows of Table III;
2. Proposition 3 becomes one sentence;
3. the ComplEx and DistMult rows of Table II become a single sentence ("family-wide, agreement
   81–100%");
4. shorten Related Work.

IJCNN allows up to 4 extra pages at $100 each.

---

## 9. Reviewer risks and prepared answers

| Likely criticism | Answer |
|---|---|
| "Frequency bias in these benchmarks is known (Rossi 2021, CoDEx 2020)." | Yes, and we cite both in the introduction. They measure the data. We isolate the part of the *trained model* that cannot depend on the entity, compare it with the counts, and show for which answers the two disagree. |
| "Counting predicts invariance better than your method. Why use it?" | Reported in the abstract, with the CI. For a generic-answer warning, count. Counts cannot say whether the *model* relies on the regularity: 23% of the frequency-top correct answers are head-reliant. |
| "The decomposition is trivial multilinear algebra." | Agreed, and we say so. It is the tool. The contribution is the finding obtained with it, plus the evaluation consequences (logit deletion is tautological; IG and GxI collapse to C). |
| "The head/prior split depends on an arbitrary reference." | Yes. That is why every claim rests on ranking tests (PS) and on the reference-free head-invariance test (agreement 81–100%). Zero vs mean reference: 51% vs 45% PS, 86% vs 85% agreement. |
| "Only works for Tucker-family models." | True, and stated. This family remains among the most accurate. Head reliance generalises wherever head-dependent and head-independent terms separate. ConvE, GNNs and TransE need approximations; that is future work. |
| "DAR is just gradient cosine re-weighted." | Yes, and the paper says so. It is a side experiment on whether the re-weighting helps, and it does not visibly help. Its speed is shared with gradient cosine. |
| "FB k=1 is not significant." | Stated honestly. A single fact rarely matters on FB, which is itself a finding, since predictions rest on redundant evidence. k=3 is significant for 4 methods. |
| "WN results are dominated by a dataset artefact." | Yes, and the explanations *found* it: the top fact is the mirror triple for 88–89 of 100. k=3 still separates DAR from CRIAGE and TracIn. |
| "Kelpie re-implemented, deviations; no Kelpie++." | Deviations are listed in the setup. Kelpie++ is cited. GRainsaCK/PyKEEN does not support our BN-TuckER directly. |
| "No user study." | Acknowledged in Limitations. Cards follow the XAI question bank and LP-DIXIT's single-fact finding. An optional LP-DIXIT (LLM-simulated user) run would partly address this (§12). |
| "Only 100 predictions for retraining." | This follows Kelpie's protocol, with 28 full retrains and matched controls. It limits power, so we do not claim equivalence between methods, and we do not claim that retraining confirms the prior-supported label. |
| "Retraining uses 200 epochs, not 500." | M0 itself is the 200-epoch model, so explanation and retraining are matched. M0 is close to the full models (MRR 0.342 vs 0.354 on FB). |
| "Single seed." | True for the 9 base models, and stated as a limitation. The frequency effect is not a single-seed accident in one model: three separately trained models show it on FB15k-237. More seeds are the cheapest way to strengthen the paper (§12). |
| "Removing the union for 100 predictions at once lets explanations interact." | This is the standard Kelpie protocol. The Random control removes the same number of facts in the same way, so the comparison is fair. |

---

## 10. Limitations (already in the draft, keep them)

* Exactness needs the multi-affine eval-mode form.
* The head/prior split depends on a reference; the totals and the total contrastive margin do not.
* Counting predicts head invariance slightly better than the decomposition on FB15k-237.
* The retraining study does not confirm the prior-supported label (margin confound, §7.3).
* DAR is a relevance score, not an exact decomposition over facts.
* Retraining uses Kelpie's 100-prediction protocol with a reduced budget.
* There is no user study.
* The LP numbers are from one seed per model.

---

## 11. History: decisions and corrections

These are useful for the rebuttal and for honesty. Do not repeat the abandoned claims.

1. **v1 (original repository) had an axis-swap bug.** The relation-first core was reshaped as
   head-first, which explains a different function. Fixed in v2 and kept as the "Legacy" baseline.
2. **Retraining reshuffle bug (found by internal review, 2026-12-08).**
   - Removing facts used to change the minibatch order, so "flips" mixed chaos with real
     necessity.
   - Fixed by forming minibatches over the full-data keys. All earlier removal retrains were
     discarded and kept in `results/necessity/fb15k237/superseded_reshuffle/` for transparency.
3. **"S_bias = popularity" was dropped.**
   - The raw offset dominates the logit mass but is nearly constant: a calibration offset.
   - It is not positively correlated with entity degree.
   - Claims now use centred sources; S_prior, not S_bias, is the degree effect.
4. **The reference changed from zero to the mean entity.** With the zero reference ComplEx has no
   prior at all, and the mean-entity reference raised its agreement with invariance from 57% to
   81%. The zero reference is kept as the robustness check.
5. **Case studies were re-run with the mean-entity reference** for consistency (commit d95b4e3). The
   examples changed to Rocky V and Inouye.
6. **The framing of DAR was downgraded** from a "new method" to a "cheap decomposition-aligned
   baseline", after the novelty check found Bhardwaj et al. 2021. DAR's results support this:
   tied with the best methods, not better.
7. **The main message changed (15 December 2026).** A similarity search found Rossi et al. 2021 and the
   frequency baseline of CoDEx. We had not compared against counting. When we did:
   - counting alone explained most of the prior-supported label and predicted invariance slightly
     better, so the finding is now stated as "the models often reproduce relation–answer
     frequencies";
   - "retraining confirms" was withdrawn, because random removal also flips 0 of 39 and margins
     differ (§7.3);
   - DAR's ">700× faster" headline was dropped, because gradient cosine is as fast and nearly
     identical;
   - CoDEx-M was added as a third dataset;
   - the old title, *Is This Prediction About Your Entity at All?*, was dropped, because
     prior-supported does not mean that the model ignored the entity.
8. **Earlier headline wording changes (now superseded by 7):**
   - "never prior-supported" became "removing their top fact ... none of the prior-supported
     ones", because at k=3 2 of 39 flip;
   - "750× faster" became "over 700× faster on both datasets".

---

## 12. Before submission: checklist

**Venue.** Two realistic options. The paper cannot be under review at both at once.

| | IJCNN 2027 | xAI World Conference 2027 |
|---|---|---|
| Deadline | 31 January 2027 | 1 February 2027 |
| Fit | XAI topic area and special session at a broad neural-network conference | the whole conference is XAI |
| Format | IEEE, 6 pages (up to 4 more at $100 each) | Springer LNCS, 16–20 pages full, 10–16 short, references included |
| Review | double-blind | single-blind |
| State of the draft | formatted for it, but probably over 6 pages after the additions | needs porting to LNCS; room for the counting analysis without cuts |

Recommendation: xAI 2027, because the counting comparison and its caveats need the space and the
audience is the right one. Re-check both calls for papers before deciding.

**IJCNN 2027:**

- deadline **31 January 2027** (regular and special sessions);
- notification 15 March;
- Cape Town, 14–18 June 2027;
- submit via Microsoft CMT;
- topic area 9 "Trustworthy and Explainable AI". In CMT, also select the special session "2nd
  Explainable Deep Neural Networks for Trustworthy AI" if it fits.

**Required:**

- [ ] **Compile and check the page count.** The draft has never been compiled, because there is
      no TeX engine on the dev machine. Upload `paper/ieee/main.tex`, `paper/refs.bib` and
      `paper/generated/*` to Overleaf, keeping the folder layout: `main.tex` reads
      `../generated/` and `../refs.bib`. Use IEEEtran conference, US Letter, no page numbers.
      The limit is 6 pages including references. **The 15 December additions made the draft longer, so
      expect to cut** (§8) or to pay for extra pages.
- [ ] **Double-blind.** Keep `\anontrue`. Replace `\RES{anonymised-repo-url}` with an anonymised
      mirror of this repository, for example https://anonymous.4open.science. Do **not** link the
      GitHub repository with names in it. A public preprint and repository are allowed, but the
      paper itself must not reveal the authors.
- [ ] **AI-use disclosure** in the Acknowledgment, which IJCNN requires. For example: "An AI
      assistant (Claude, Anthropic) was used to help write code and draft text; the authors
      verified all code, results and text and take full responsibility." Adapt it to what was
      actually done, and do the verification before signing it. IJCNN also asks that sections using
      AI-generated text cite the AI system.
- [ ] **Plagiarism scan** (Turnitin or iThenticate through the university). It has not been run. The
      similarity check so far was a search for similar *ideas*.
- [ ] Remove any remaining `\RES{...}` red placeholders: `grep -n RES paper/ieee/main.tex`. The
      remaining ones are the repo URL, the acknowledgements and the `\providecommand` fallbacks,
      which are unused once `numbers.tex` exists.
- [ ] Proofread the abstract (≤ 250 words), check every `\ref`, and resolve `?` citations.
- [ ] Re-run the novelty queries (NOVELTY.md (a)–(d)) on Google Scholar for 2025–2026 papers.
- [ ] Re-check the three references flagged in NOVELTY.md under "Things that could not be
      verified": Betz et al. 2022, Janik & Costabello, and the Arduini et al. author list.

**Optional (strengthens the paper):**

- [ ] **LP-DIXIT simulated-user study** (Barile et al. WWW 2025): run our cards and the k=1 facts
      through an LLM-simulated user. This addresses "no user study". It is a few GPU or API hours.
- [ ] Kelpie++ as an extra baseline. Its code is in GRainsaCK/PyKEEN but needs porting to
      BN-TuckER.
- [ ] **More seeds** for the base models (1–2 h each on a laptop GPU), to put error bars on the
      prior-supported share. The most useful addition.
- [ ] Margin-matched retraining with 200 or more pairs, if the paper should claim that the label
      predicts the effect of removing facts.
- [ ] Port the final text back to the LNCS draft (`paper/main.tex`) if submitting to SAI
      Computing/IntelliSys.

**Camera-ready (after acceptance):**

- switch to `\anonfalse`;
- authors: Aritra Ghosh Dastidar and Samrudhi Rao, PES University;
- add the real GitHub URL and the release tag;
- add acknowledgements.

---

## 13. Repository map, and how numbers flow into the paper

```
xtucker/                 library: data loading, TuckerFamily model + folded BN, ExactExplainer,
                         dimension deletion, fact explainers (DAR, Kelpie, CRIAGE, TracIn, GradCos),
                         LP training/ranking, statistics (McNemar, Holm, bootstrap)
scripts/
  get_data.sh            download datasets (checked against checksums.sha256)
  train_model.py         train the 9 models + 2 retraining base models
  verify_checkpoint.py   exactness over all test queries          → results/verify_*.json
  source_analysis.py     sources, centred shares, prior-supported → results/sources/
  head_invariance.py     reference-free invariance                → results/invariance/
  frequency_baseline.py  counting baseline against the prior     → results/frequency/
  prior_vs_counts.py     prior against counts, per relation       → results/frequency/
  margin_check.py        margin-matched re-analysis of retraining → results/necessity/fb15k237/
  dimension_eval.py      rank-flip deletion of core entries       → results/dim/
  fact_proxy_eval.py     500-prediction proxy, DAR variant choice → results/facts/
  pick_dar_variant.py    chooses DAR variant on validation
  necessity_retrain.py   full-retraining necessity (28 retrains)  → results/necessity/
  case_studies.py        explanation cards                        → results/case_studies/
  make_tables.py         ALL tables + numbers.tex                 → paper/generated/
  make_figures.py        ALL figures (PDF + PNG)                  → paper/generated/
tests/                   38 unit tests (exactness in float64, family cores, deletion, facts, LP)
notebooks/
  reproduce_all.ipynb    whole project end to end, explained, resumable, Colab-ready
  verify_results.ipynb   independent re-derivation of every claim (320 checks)
  *.py                   the notebooks' sources (percent format); rebuild with py2ipynb.py
paper/ieee/main.tex      IJCNN draft      paper/refs.bib   paper/generated/  paper/*.md notes
checkpoints/             *_metrics.json in git; *.pth in the GitHub release v2.0
legacy/                  v1 notebooks (kept for history; contain the axis-swap bug)
```

**To change a number in the paper,** never edit the `.tex` by hand:

1. re-run the script that writes the result file (see the table above, or REPRODUCE.md);
2. run `python scripts/make_tables.py && python scripts/make_figures.py`;
3. the paper picks up the macros, for example `\numfbPriorSupported{}`.

To add a new number, add a `num("name", value)` call in `make_tables.py`.

**Claim → script → file → macro → notebook check:** the full table is in
[REPRODUCE.md](REPRODUCE.md).

**Compute budget** (RTX 4050 Laptop, 6 GB):

| Task | Time |
|---|---|
| TuckER, 500 epochs | ≈2.3 h (FB), ≈2.1 h (WN) |
| DistMult / ComplEx | 1.0–1.4 h each |
| One necessity retrain | 55 min (FB), 25 min (WN) |
| CoDEx-M: 3 models with all analyses | ≈1.9 h |
| Everything from scratch | ≈34 h |
| Verification from released checkpoints | ≈35 min |

On a Colab T4, expect roughly 1.5–2× these times.

---

## 14. Glossary

* **PS (prior-supported):** the answer stays filtered top-1 when the head is replaced by the
  reference.
* **HR (head-reliant):** a top-1 prediction that is not PS.
* **Head invariance:** the share of 100 random other heads of r that get the same answer from the
  unmodified model.
* **Centred sources:** the sources computed with `e_t − mean(E)`. Ranking is unchanged and the
  per-query constants are removed.
* **ρ (head reliance):** the centred |S_head| share.
* **Flip:** the explained prediction loses filtered rank 1.
* **M0:** the 200-epoch, seed-0 TuckER that is explained and retrained in the necessity
  experiment.
* **Counting baseline:** ranks answers by `n(·, r, t)`, their training frequency with the relation.
* **DAR:** Decomposition-Aligned Relevance, `cos(e_h⊙∇_{e_h}ℓ_q, e_h⊙∇_{e_h}ℓ_f)`.
* **Legacy:** the v1 attribution with the axis-swap bug.
