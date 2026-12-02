#!/usr/bin/env bash
# Copy the small outputs of the baseline, the MoE, the comparison and the EDA from outputs/ to results/,
# which is committed. Model checkpoints (model.pt) and the EDA image-statistics cache are left out.
#
# Usage (from the repo root): bash scripts/collect_results.sh

set -euo pipefail

for model in baseline moe; do
  mkdir -p "results/$model"
  cp "outputs/$model"/{config.json,history.csv,scores_val.csv,scores_test.csv} "results/$model/"
done
cp outputs/moe/gate_history.csv results/moe/
mkdir -p results/baseline/figures results/compare/figures results/eda/figures
cp outputs/baseline/figures/*.png results/baseline/figures/
cp outputs/compare/*.csv results/compare/
cp outputs/compare/figures/*.png results/compare/figures/
cp outputs/eda/summary.csv results/eda/
cp outputs/figures/*.png results/eda/figures/
echo "copied to results/:"
find results -type f | sort
