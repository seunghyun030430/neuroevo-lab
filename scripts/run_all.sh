#!/usr/bin/env bash
# Full experiment: 7 architectures x N seeds, then OOD evaluation, report and viewer.
# usage: scripts/run_all.sh [GENS] [SEEDS]
set -euo pipefail
cd "$(dirname "$0")/.."
GENS=${1:-500}
SEEDS=${2:-5}
PY=.venv/bin/python
mkdir -p runs logs
for seed in $(seq 0 $((SEEDS - 1))); do
  for arch in mlp mlp_small mlp_hebb gru pyr pyr_hebb pyr_add; do
    echo "=== $arch seed $seed ==="
    $PY -u -m pneuro.evolve --arch "$arch" --gens "$GENS" --seed "$seed" --out runs \
      | tee "logs/${arch}_s${seed}.log"
  done
done
$PY -u -m pneuro.evaluate --runs runs --out results | tee logs/evaluate.log
$PY -u -m pneuro.report --runs runs --results results
$PY -u -m pneuro.export --runs runs --results results --out viewer/index.html
echo "done -> results/report.md, viewer/index.html"
