#!/bin/bash
# Stage 2 (after base models): analyses on final models, then the retraining protocol.
set -u
cd "$(dirname "$0")/.."
E_FB=${E_FB:-200}; E_WN=${E_WN:-200}
run() { echo "=== $(date +%H:%M) $*"; "$@" || echo "!!! FAILED: $*"; }
# --- cheap analyses on the final (500-epoch) TuckER models + family
for spec in "FB15k-237 fb15k237" "WN18RR wn18rr"; do
  set -- $spec; D=$1; S=$2
  for K in tucker distmult complex; do
    [ -f checkpoints/${S}_${K}_s0.pth ] || continue
    run python scripts/verify_checkpoint.py --data $D --kind $K --ckpt checkpoints/${S}_${K}_s0.pth --out results/verify_${S}_${K}.json
    run python scripts/source_analysis.py --data $D --kind $K --ckpt checkpoints/${S}_${K}_s0.pth --out results/sources/${S}_${K}.json
    run python scripts/source_analysis.py --data $D --kind $K --ckpt checkpoints/${S}_${K}_s0.pth --reference bn_mean --out results/sources/${S}_${K}_refmean.json
    run python scripts/head_invariance.py --data $D --kind $K --ckpt checkpoints/${S}_${K}_s0.pth --sources results/sources/${S}_${K}_raw.npz --out results/invariance/${S}_${K}.json
  done
  run python scripts/dimension_eval.py --data $D --kind tucker --ckpt checkpoints/${S}_tucker_s0.pth --out results/dim/${S}_tucker
  run python scripts/case_studies.py --data $D --ckpt checkpoints/${S}_tucker_s0.pth --out results/case_studies/${S}.md --n 6
done
# --- retraining protocol: model under explanation M0 = same seed + budget as every retrain
for spec in "WN18RR wn18rr $E_WN"; do   # FB15k-237 runs separately (scripts/run_fb_facts.sh)
  set -- $spec; D=$1; S=$2; E=$3
  M0=checkpoints/${S}_tucker_ret_e${E}.pth
  [ -f $M0 ] || run python scripts/train_model.py --data $D --kind tucker --epochs $E --eval_every 0 --out $M0
  P=results/facts/${S}_proxy_valid.json
  [ -f $P ] || run python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split valid --n 200 --out $P
  V=$(python scripts/pick_dar_variant.py $P); echo "DAR variant for $D: $V"
  run python scripts/necessity_retrain.py --data $D --ckpt $M0 --epochs $E --n 100 --k 1 3 --dar_variant $V --out results/necessity/${S}
  run python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split test --n 500 --out results/facts/${S}_proxy_test.json \
      --methods DAR-$V TracIn GradCos CRIAGE Kelpie Random
done
echo STAGE2_DONE
