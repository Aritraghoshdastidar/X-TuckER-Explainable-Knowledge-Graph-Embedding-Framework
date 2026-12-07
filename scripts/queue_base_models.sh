#!/bin/bash
# Sequential GPU queue: base models for all experiments.
cd "$(dirname "$0")/.."
python scripts/train_model.py --data FB15k-237 --kind tucker   --out checkpoints/fb15k237_tucker_s0.pth
python scripts/train_model.py --data WN18RR    --kind tucker   --out checkpoints/wn18rr_tucker_s0.pth
python scripts/train_model.py --data FB15k-237 --kind distmult --out checkpoints/fb15k237_distmult_s0.pth
python scripts/train_model.py --data FB15k-237 --kind complex  --out checkpoints/fb15k237_complex_s0.pth
python scripts/train_model.py --data WN18RR    --kind distmult --out checkpoints/wn18rr_distmult_s0.pth
python scripts/train_model.py --data WN18RR    --kind complex  --out checkpoints/wn18rr_complex_s0.pth
echo QUEUE_DONE
