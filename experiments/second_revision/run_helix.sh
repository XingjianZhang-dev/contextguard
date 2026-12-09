#!/usr/bin/env bash
# HELIX of the second revision: train every fit of a study, then evaluate every checkpoint.
# Usage: bash experiments/second_revision/run_helix.sh {budget|beyond}   (PARALLEL fits at a time, default 4)
#
#   budget   8 primary configurations: the published recipe re-run with logging (8 fits) and the extended
#            budget with seeds 2021-2023 (24 fits); 3 x 160 evaluation runs + 5 runs of the re-run recipe
#   beyond   held-out configurations and new sensor networks, both recipes, seed 2021; 280 evaluation runs
#
# Training logs go to logs/second_revision/helix_<study>/training_logs, checkpoints to artifacts/.
# A fit whose checkpoint exists is skipped, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/../.."
STUDY=${1:?usage: run_helix.sh {budget|beyond}}
PARALLEL=${PARALLEL:-4}
[ "$STUDY" = budget ] && LOGS=logs/second_revision/helix_budget/training_logs \
                      || LOGS=logs/second_revision/helix_beyond_primary/training_logs
mkdir -p "$LOGS"
export LOGS

train_one() {
  local name="${1%%|*}" args="${1#*|}"
  local out; out=$(echo "$args" | sed 's/.*--output //')
  [ -f "$out/manifest.json" ] && return
  .venv/bin/python experiments/original/scripts/train_helix_imputer.py $args > "$LOGS/$name.log" 2>&1
}
export -f train_one

JOBS=$(.venv/bin/python experiments/second_revision/helix_jobs.py train "$STUDY")
# the published recipe is trained first, one fit at a time; the extended fits then run in parallel
echo "$JOBS" | grep '^published_' | while read -r job; do train_one "$job"; done
echo "$JOBS" | grep '^extended_' | xargs -d '\n' -P "$PARALLEL" -I{} bash -c 'train_one "$@"' _ {}
.venv/bin/python experiments/second_revision/helix_jobs.py eval "$STUDY" "$PARALLEL"
