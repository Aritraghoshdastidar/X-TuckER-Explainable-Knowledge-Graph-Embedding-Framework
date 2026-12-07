#!/bin/bash
# Download FB15k-237 and WN18RR (splits as distributed with the original TuckER code)
# plus entity names (KG-BERT release) used only for human-readable explanation cards.
set -e
cd "$(dirname "$0")/.."
for d in FB15k-237 WN18RR; do
  mkdir -p data/$d
  for s in train valid test; do
    curl -sfL "https://raw.githubusercontent.com/ibalazevic/TuckER/master/data/$d/$s.txt" -o data/$d/$s.txt
  done
  curl -sfL "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/$d/entity2text.txt" -o data/$d/entity2text.txt
  wc -l data/$d/*.txt
done
