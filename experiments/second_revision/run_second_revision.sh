#!/usr/bin/env bash
# Run the forecasting sets of the second revision.
# Usage: bash experiments/second_revision/run_second_revision.sh {new_sources|calibration_baseline|checks|all}
#
#   new_sources            Appliances and Beijing PM2.5: 3 forecasters x 5 methods (300 runs); Beijing PM10
#                          and NO2: 3 forecasters x {topology, ContextGuard} (120 runs); clean reference (24)
#   calibration_baseline   every ContextGuard cell of the study with the gate calibrated against the
#                          deployed fallback: primary (160), TiRex (80), held-out (180), new sources (120)
#   checks                 the reference cells of the evaluator checks (12 runs)
#
# Every cell uses severities {1, 3}, fault seeds 201-205, context 512, horizon 48 and the official test
# windows. Runs are resumable and independent. Outputs go to $OUT (default logs/second_revision).
# Build the four networks first: python experiments/second_revision/build_new_sources.py
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-logs/second_revision}
FIVE="topology contextguard_adaptive contextguard ridge_gated lw_gated"
TWO="topology contextguard_adaptive"
DEPCAL=experiments/second_revision/evaluate_calibration_baseline.py

python_for() { [ "$1" = tirex ] && echo .venv-tirex/bin/python || echo .venv/bin/python; }
model_path() {
  case $1 in
    chronos2) echo models/amazon-chronos-2 ;;
    timesfm25) echo models/google-timesfm-2.5-200m-pytorch ;;
    tirex) echo NX-AI/TiRex ;;
  esac
}
# evaluate <script> <set> <key> <path> <horizon> <model> [--corruption clean] <methods...>
evaluate() {
  local script=$1 set=$2 key=$3 path=$4 horizon=$5 model=$6; shift 6
  local extra=()
  if [ "$1" = --corruption ]; then extra=(--corruption "$2"); shift 2; fi
  "$(python_for "$model")" "$script" --dataset-key "$key" --dataset-path "$path" --prediction-length "$horizon" \
    --model "$model" --model-path "$(model_path "$model")" "${extra[@]}" --repairs "$@" --output-root "$OUT/$set" --resume
}

run_new_sources() {
  for model in chronos2 timesfm25 tirex; do
    for key in uci_appliances_10T uci_beijing_pm25_H; do
      evaluate experiments/evaluate.py new_sources $key data/new/$key 48 $model $FIVE
      evaluate experiments/evaluate.py new_sources_clean $key data/new/$key 48 $model --corruption clean $TWO
    done
    for key in uci_beijing_pm10_H uci_beijing_no2_H; do
      evaluate experiments/evaluate.py new_sources $key data/new/$key 48 $model $TWO
      evaluate experiments/evaluate.py new_sources_clean $key data/new/$key 48 $model --corruption clean $TWO
    done
  done
}

run_calibration_baseline() {
  while IFS=$'\t' read -r key path horizon; do
    for model in chronos2 timesfm25; do
      evaluate $DEPCAL calibration_baseline/primary "$key" "data/GiftEval/$path" "$horizon" $model contextguard_depcal
    done
    evaluate $DEPCAL calibration_baseline/tirex "$key" "data/GiftEval/$path" "$horizon" tirex contextguard_depcal
  done < experiments/configs/primary.tsv
  while IFS=$'\t' read -r key path horizon; do
    for model in chronos2 timesfm25 tirex; do
      evaluate $DEPCAL calibration_baseline/heldout "$key" "data/GiftEval/$path" "$horizon" $model contextguard_depcal
    done
  done < experiments/configs/heldout.tsv
  for key in uci_appliances_10T uci_beijing_pm25_H uci_beijing_pm10_H uci_beijing_no2_H; do
    for model in chronos2 timesfm25 tirex; do
      evaluate $DEPCAL calibration_baseline/new_sources $key data/new/$key 48 $model contextguard_depcal
    done
  done
}

run_checks() {
  # a TiRex cell of the revision records, and cells of the new sources that were first computed on CPU
  .venv-tirex/bin/python experiments/evaluate.py --dataset-key jena_10T --dataset-path data/GiftEval/jena_weather/10T \
    --prediction-length 48 --model tirex --model-path NX-AI/TiRex --severities 1 --seeds 201 --repairs $TWO \
    --output-root "$OUT/evaluator_check/tirex_reference" --resume
  for model in chronos2 timesfm25; do
    for key in uci_appliances_10T uci_beijing_pm25_H; do
      .venv/bin/python experiments/evaluate.py --dataset-key $key --dataset-path data/new/$key --prediction-length 48 \
        --model $model --model-path "$(model_path $model)" --severities 1 --seeds 201 --repairs $TWO \
        --output-root "$OUT/evaluator_check/gpu_vs_cpu" --resume
    done
  done
  # two ContextGuard cells with the evaluator of the original study, which runs HELIX
  .venv/bin/python experiments/second_revision/helix_jobs.py check
}

case ${1:-all} in
  new_sources) run_new_sources ;;
  calibration_baseline) run_calibration_baseline ;;
  checks) run_checks ;;
  all) run_new_sources; run_calibration_baseline; run_checks ;;
  *) echo "usage: $0 {new_sources|calibration_baseline|checks|all}" >&2; exit 2 ;;
esac
