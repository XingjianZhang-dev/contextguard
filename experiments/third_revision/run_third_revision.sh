#!/usr/bin/env bash
# Run the forecasting set of the third revision: the 2 x 2 decomposition of the gate.
# Usage: bash experiments/third_revision/run_third_revision.sh {primary|new_sources|all}
#
#   primary       8 primary configurations x {Chronos-2, TimesFM 2.5} x 5 methods (800 runs)
#   new_sources   4 sensor networks x {Chronos-2, TimesFM 2.5} x 5 methods (400 runs)
#
# Methods: topology, ContextGuard without the gate, with the weight only, with the threshold only, and with
# the gate. Every cell uses severities {1, 3}, fault seeds 201-205, context 512 and the official test
# windows. Runs are resumable and independent. Outputs go to $OUT (default logs/third_revision/gate_variants).
# The archived runs were computed on CPU; for that, replace "cuda" by "cpu" in experiments/evaluate.py and
# experiments/original/scripts/run_gift_fault_eval.py (see experiments/third_revision/README.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-logs/third_revision/gate_variants}
FIVE="topology contextguard contextguard_weight contextguard_threshold contextguard_adaptive"
model_path() {
  case $1 in
    chronos2) echo models/amazon-chronos-2 ;;
    timesfm25) echo models/google-timesfm-2.5-200m-pytorch ;;
  esac
}
evaluate() { # set key path horizon model
  .venv/bin/python experiments/third_revision/evaluate_gate_variants.py --dataset-key "$2" --dataset-path "$3" \
    --prediction-length "$4" --model "$5" --model-path "$(model_path "$5")" --repairs $FIVE \
    --output-root "$OUT/$1" --resume
}
run_primary() {
  while IFS=$'\t' read -r key path horizon; do
    for model in chronos2 timesfm25; do evaluate primary "$key" "data/GiftEval/$path" "$horizon" $model; done
  done < experiments/configs/primary.tsv
}
run_new_sources() {
  for key in uci_appliances_10T uci_beijing_pm25_H uci_beijing_pm10_H uci_beijing_no2_H; do
    for model in chronos2 timesfm25; do evaluate new_sources $key data/new/$key 48 $model; done
  done
}
case ${1:-all} in
  primary) run_primary ;;
  new_sources) run_new_sources ;;
  all) run_primary; run_new_sources ;;
  *) echo "usage: $0 {primary|new_sources|all}" >&2; exit 2 ;;
esac
