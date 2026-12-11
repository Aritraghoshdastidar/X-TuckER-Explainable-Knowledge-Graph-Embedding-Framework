#!/bin/bash
# Stage 3 (resume after the 2026-12-08 pause): finish everything except the FB15k-237 fact
# pipeline, which is complete. Every step is resumable or cheap to redo.
set -u
cd "$(dirname "$0")/.."
E_WN=${E_WN:-200}
run() { echo "=== $(date +%H:%M) $*"; "$@" || echo "!!! FAILED: $*"; }

# 1. FB15k-237 dimension-level deletion (resumes from records.jsonl)
run python scripts/dimension_eval.py --data FB15k-237 --kind tucker --ckpt checkpoints/fb15k237_tucker_s0.pth \
    --out results/dim/fb15k237_tucker

# 2. WN18RR analyses for the whole family (three references + reference-free invariance)
for K in tucker distmult complex; do
  C=checkpoints/wn18rr_${K}_s0.pth
  run python scripts/verify_checkpoint.py --data WN18RR --kind $K --ckpt $C --out results/verify_wn18rr_${K}.json
  run python scripts/source_analysis.py --data WN18RR --kind $K --ckpt $C --out results/sources/wn18rr_${K}.json
  run python scripts/source_analysis.py --data WN18RR --kind $K --ckpt $C --reference bn_mean --out results/sources/wn18rr_${K}_refmean.json
  run python scripts/source_analysis.py --data WN18RR --kind $K --ckpt $C --reference entity_mean --out results/sources/wn18rr_${K}_refent.json
  run python scripts/head_invariance.py --data WN18RR --kind $K --ckpt $C --sources results/sources/wn18rr_${K}_raw.npz \
      --out results/invariance/wn18rr_${K}.json
done

# 3. WN18RR dimension-level deletion, explanation cards for both datasets
run python scripts/dimension_eval.py --data WN18RR --kind tucker --ckpt checkpoints/wn18rr_tucker_s0.pth \
    --out results/dim/wn18rr_tucker --n_verify 50
run python scripts/case_studies.py --data FB15k-237 --ckpt checkpoints/fb15k237_tucker_s0.pth --out results/case_studies/fb15k237.md --n 6
run python scripts/case_studies.py --data WN18RR --ckpt checkpoints/wn18rr_tucker_s0.pth --out results/case_studies/wn18rr.md --n 6

# 4. WN18RR retraining protocol (same design as FB15k-237)
D=WN18RR; S=wn18rr; E=$E_WN
M0=checkpoints/${S}_tucker_ret_e${E}.pth
[ -f $M0 ] || run python scripts/train_model.py --data $D --kind tucker --epochs $E --eval_every 0 --out $M0
P=results/facts/${S}_proxy_valid.json
[ -f $P ] || run python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split valid --n 200 --out $P
V=$(python scripts/pick_dar_variant.py $P); echo "DAR variant for $D: $V"
run python scripts/necessity_retrain.py --data $D --ckpt $M0 --epochs $E --n 100 --k 1 3 --dar_variant $V --out results/necessity/${S}
run python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split test --n 500 --out results/facts/${S}_proxy_test.json \
    --methods DAR-$V TracIn GradCos CRIAGE Kelpie Random
echo STAGE3_DONE
