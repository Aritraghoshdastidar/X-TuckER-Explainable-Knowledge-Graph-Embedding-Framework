#!/bin/bash
# FB15k-237 fact-level pipeline: DAR-variant selection on validation, retraining protocol, test proxy.
cd "$(dirname "$0")/.."
D=FB15k-237; S=fb15k237; E=200; M0=checkpoints/${S}_tucker_ret_e${E}.pth
P=results/facts/${S}_proxy_valid.json
[ -f $P ] || python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split valid --n 200 --out $P
V=$(python scripts/pick_dar_variant.py $P); echo "DAR variant for $D: $V"
python scripts/necessity_retrain.py --data $D --ckpt $M0 --epochs $E --n 100 --k 1 3 --dar_variant $V --out results/necessity/${S}
python scripts/fact_proxy_eval.py --data $D --ckpt $M0 --split test --n 500 --out results/facts/${S}_proxy_test.json \
    --methods DAR-$V TracIn GradCos CRIAGE Kelpie Random
echo FB_FACTS_DONE
