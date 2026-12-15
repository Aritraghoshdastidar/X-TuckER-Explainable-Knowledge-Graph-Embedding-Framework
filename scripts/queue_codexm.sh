#!/bin/bash
# Third dataset, CoDEx-M: train the family, then the same analyses as for the other two datasets.
# Resumable: a step whose output exists is skipped. No fact-level retraining is run on CoDEx-M.
cd "$(dirname "$0")/.."
run() { out=$1; shift; [ -f "$out" ] && { echo "skip $out"; return; }; echo "=== $(date +%H:%M) $*"; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=CoDEx-M; S=codexm
for K in tucker distmult complex; do
  C=checkpoints/${S}_${K}_s0.pth
  run checkpoints/${S}_${K}_s0_metrics.json python scripts/train_model.py --data $D --kind $K --out $C
  run results/verify_${S}_${K}.json python scripts/verify_checkpoint.py --data $D --kind $K --ckpt $C --out results/verify_${S}_${K}.json
  run results/sources/${S}_${K}.json python scripts/source_analysis.py --data $D --kind $K --ckpt $C --out results/sources/${S}_${K}.json
  run results/sources/${S}_${K}_refent.json python scripts/source_analysis.py --data $D --kind $K --ckpt $C --reference entity_mean --out results/sources/${S}_${K}_refent.json
  run results/invariance/${S}_${K}.json python scripts/head_invariance.py --data $D --kind $K --ckpt $C --sources results/sources/${S}_${K}_raw.npz --out results/invariance/${S}_${K}.json
  run results/frequency/${S}_${K}.json python scripts/frequency_baseline.py --data $D --kind $K --ckpt $C --stem ${S}_${K}
  run results/frequency/${S}_${K}_prior_vs_counts.json python scripts/prior_vs_counts.py --data $D --kind $K --ckpt $C --stem ${S}_${K}
done
run results/dim/${S}_tucker/summary.json python scripts/dimension_eval.py --data $D --kind tucker --ckpt checkpoints/${S}_tucker_s0.pth --out results/dim/${S}_tucker
echo CODEXM_DONE
