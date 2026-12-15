#!/usr/bin/env bash
# Reproduce every result in the paper from the raw datasets, end to end.
#
#   bash reproduce.sh                 # all stages, in order (about 32 GPU-hours on one RTX-class GPU)
#   bash reproduce.sh analyses paper  # only the named stages
#   FORCE=1 bash reproduce.sh train   # redo steps whose outputs already exist
#
# Stages (each step is skipped when its output exists, so an interrupted run resumes):
#   data      download FB15k-237 / WN18RR / CoDEx-M splits and entity names    (~1 min)
#   train     9 base models (Table I) + 2 retraining reference models M0       (~12 h)
#   analyses  exactness, sources, head invariance, counting baseline, 9 models (~50 min)
#   dims      dimension-level deletion on all top-1 test predictions          (~10 min)
#   cases     explanation cards                                                (~2 min)
#   facts     DAR variant (valid proxy), 14 retrains/dataset, test proxy       (~21 h)
#   paper     LaTeX tables, number macros and figures from the result files    (~1 min)
#   verify    unit tests + the end-to-end verification notebook                (~17 min)
#
# Every stage writes under results/ (and checkpoints/); `paper` only reads those files, so the
# paper's numbers are never typed by hand. See REPRODUCE.md for the claim -> file -> macro map.
set -euo pipefail
cd "$(dirname "$0")"
FORCE=${FORCE:-0}
STAGES=${*:-data train analyses dims cases facts paper verify}
DS="FB15k-237:fb15k237 WN18RR:wn18rr"     # all experiments
DS3="$DS CoDEx-M:codexm"                  # models, sources, counting baseline, deletion
KINDS="tucker distmult complex"

log() { echo "=== $(date +%H:%M:%S) $*"; }
# run OUTPUT CMD...  -- run CMD unless OUTPUT exists (FORCE=1 reruns)
run() { local out=$1; shift
        if [ "$FORCE" != 1 ] && [ -e "$out" ]; then log "skip (exists: $out)"; return; fi
        log "$*"; "$@"; }
want() { [[ " $STAGES " == *" $1 "* ]]; }

if want data; then
  [ -f data/FB15k-237/train.txt ] && [ -f data/WN18RR/train.txt ] && [ -f data/CoDEx-M/train.txt ] || bash scripts/get_data.sh
  if sha256sum -c --ignore-missing --quiet checksums.sha256; then log "checksums OK (files present so far)"
  else log "WARNING: checksum mismatch above: results may differ from the paper"; fi
fi

if want train; then
  for spec in $DS3; do D=${spec%%:*}; S=${spec##*:}
    for K in $KINDS; do      # original TuckER recipe; epochs/hyper-parameters in xtucker/models.py
      run checkpoints/${S}_${K}_s0.pth python scripts/train_model.py --data $D --kind $K --out checkpoints/${S}_${K}_s0.pth
    done
    [ "$S" = codexm ] && continue     # no retraining study on CoDEx-M
    # reference model for the retraining protocol: same recipe, 200 epochs (one retrain costs the same)
    run checkpoints/${S}_tucker_ret_e200.pth python scripts/train_model.py --data $D --kind tucker --epochs 200 \
        --eval_every 0 --out checkpoints/${S}_tucker_ret_e200.pth
  done
fi

if want analyses; then
  for spec in $DS3; do D=${spec%%:*}; S=${spec##*:}
    for K in $KINDS; do C=checkpoints/${S}_${K}_s0.pth
      run results/verify_${S}_${K}.json python scripts/verify_checkpoint.py --data $D --kind $K --ckpt $C --out results/verify_${S}_${K}.json
      run results/sources/${S}_${K}.json         python scripts/source_analysis.py --data $D --kind $K --ckpt $C --out results/sources/${S}_${K}.json
      run results/sources/${S}_${K}_refmean.json python scripts/source_analysis.py --data $D --kind $K --ckpt $C --reference bn_mean --out results/sources/${S}_${K}_refmean.json
      run results/sources/${S}_${K}_refent.json  python scripts/source_analysis.py --data $D --kind $K --ckpt $C --reference entity_mean --out results/sources/${S}_${K}_refent.json
      run results/invariance/${S}_${K}.json python scripts/head_invariance.py --data $D --kind $K --ckpt $C \
          --sources results/sources/${S}_${K}_raw.npz --out results/invariance/${S}_${K}.json
      run results/frequency/${S}_${K}.json python scripts/frequency_baseline.py --data $D --kind $K --ckpt $C --stem ${S}_${K}
      run results/frequency/${S}_${K}_prior_vs_counts.json python scripts/prior_vs_counts.py --data $D --kind $K --ckpt $C --stem ${S}_${K}
    done
  done
fi

if want dims; then
  run results/dim/fb15k237_tucker/summary.json python scripts/dimension_eval.py --data FB15k-237 --kind tucker \
      --ckpt checkpoints/fb15k237_tucker_s0.pth --out results/dim/fb15k237_tucker --n_verify 5
  run results/dim/wn18rr_tucker/summary.json python scripts/dimension_eval.py --data WN18RR --kind tucker \
      --ckpt checkpoints/wn18rr_tucker_s0.pth --out results/dim/wn18rr_tucker --n_verify 50
  run results/dim/codexm_tucker/summary.json python scripts/dimension_eval.py --data CoDEx-M --kind tucker \
      --ckpt checkpoints/codexm_tucker_s0.pth --out results/dim/codexm_tucker --n_verify 5
fi

if want cases; then
  for spec in $DS; do D=${spec%%:*}; S=${spec##*:}
    run results/case_studies/${S}.md python scripts/case_studies.py --data $D --ckpt checkpoints/${S}_tucker_s0.pth \
        --out results/case_studies/${S}.md --n 6
  done
fi

if want facts; then
  for spec in $DS; do D=${spec%%:*}; S=${spec##*:}; M0=checkpoints/${S}_tucker_ret_e200.pth
    P=results/facts/${S}_proxy_valid.json
    run $P python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split valid --n 200 --out $P
    V=$(python scripts/pick_dar_variant.py $P); log "DAR variant for $D (chosen on validation): $V"
    # resumable: finished retrains (results/necessity/$S/retrain_*.json) are kept
    run results/necessity/${S}/summary.json python scripts/necessity_retrain.py --data $D --ckpt $M0 --epochs 200 \
        --n 100 --k 1 3 --dar_variant $V --out results/necessity/${S}
    run results/facts/${S}_proxy_test.json python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split test --n 500 \
        --out results/facts/${S}_proxy_test.json --methods DAR-$V TracIn GradCos CRIAGE Kelpie Random
  done
  run results/necessity/fb15k237/margin_check.json python scripts/margin_check.py
fi

if want paper; then
  log "tables, macros, figures"; python scripts/make_tables.py && python scripts/make_figures.py
fi

if want verify; then
  log "unit tests"; python -m pytest -q tests
  log "end-to-end verification notebook"; python notebooks/py2ipynb.py verify_results
  python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/verify_results.ipynb
  python - <<'EOF'
import json
nb = json.load(open("notebooks/verify_results.ipynb", encoding="utf-8"))
out = "".join("".join(o.get("text", "")) for o in nb["cells"][-1].get("outputs", []))
print(out.strip().splitlines()[-1] if out.strip() else "no summary output")
EOF
fi
log "done: $STAGES"
