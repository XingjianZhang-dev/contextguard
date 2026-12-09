# Experiments of the second revision

All runs use the evaluators of the earlier studies without change: `experiments/evaluate.py` for the
forecasting runs and `experiments/original/scripts/` for HELIX. Outputs are written to
`logs/second_revision/<set>` in the layout of `records/second_revision/`, so
`CONTEXTGUARD_RECORDS=logs make second-revision` analyses a rerun instead of the archive.

| Step | Command | Runs |
|---|---|---:|
| New data sources | `python experiments/second_revision/build_new_sources.py` | – |
| Forecasting sets | `bash experiments/second_revision/run_second_revision.sh all` | 996 |
| HELIX training budget (primary configurations) | `bash experiments/second_revision/run_helix.sh budget` | 485 |
| HELIX on held-out configurations and new networks | `bash experiments/second_revision/run_helix.sh beyond` | 280 |

## New data sources

`build_new_sources.py` downloads two archives from the UCI Machine Learning Repository, verifies their
SHA-256 values and writes four configurations to `data/new/`:

| Configuration | Source | Channels | Steps |
|---|---|---:|---:|
| `uci_appliances_10T` | Appliances Energy Prediction ([10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)), 10 minutes | 27 | 19,735 |
| `uci_beijing_pm25_H` | Beijing Multi-Site Air Quality ([10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G)), PM2.5 at 12 stations, hourly | 12 | 35,064 |
| `uci_beijing_pm10_H` | the same network, PM10 | 12 | 35,064 |
| `uci_beijing_no2_H` | the same network, NO2 | 12 | 35,064 |

Both datasets are distributed by the repository under CC BY 4.0. The only preprocessing is the removal of
one of two identical random-noise columns of the Appliances data; missing values are kept. The script
checks the values of every configuration against the hash recorded in
`experiments/configs/new_sources.json`; the `fingerprint` in that file is the directory fingerprint that the
run manifests record. Horizon 48, context 512 and the split rule are those of the primary protocol.

## Forecasting sets (`run_second_revision.sh`)

* `new_sources`: the four networks with Chronos-2, TimesFM 2.5 and TiRex, severities {1, 3}, fault seeds
  201–205. Appliances and Beijing PM2.5 run topology, ContextGuard, ungated ContextGuard, gated ridge and
  gated Ledoit–Wolf; Beijing PM10 and NO2 run topology and ContextGuard. A clean-input reference is run
  for every network and forecaster.
* `calibration_baseline`: every ContextGuard cell of the study (primary, TiRex, held-out, new sources;
  540 runs) with the gate calibrated against the deployed fallback, implemented by
  `evaluate_calibration_baseline.py` as one additional method of the revision evaluator.
* `checks`: the reference cells behind `results/summaries/second_revision/evaluator_checks.json`.

The archived Chronos-2 and TimesFM 2.5 runs on Appliances and Beijing PM2.5 (200 runs and 8 clean
references; `peak_cuda_memory_bytes` is 0 in their manifests) were computed on CPU with the same
evaluator, with the forecaster placed on the CPU. Eight of these runs were repeated
on the GPU and agree to within 4 × 10⁻⁷ relative difference (`evaluator_check/gpu_vs_cpu`). All other
runs used one NVIDIA RTX PRO 6000 Blackwell GPU.

## HELIX (`run_helix.sh`, `helix_jobs.py`)

* `budget`: the published recipe (10 epochs, patience 3, seed 2021) is re-run with its training log, then
  HELIX is trained with 100 epochs, patience 10 and seeds 2021–2023 on the eight primary configurations.
  Only epochs, patience, seed and output folder differ from
  `experiments/original/configs/helix_imputer_train.json`. Every archived HELIX run is then repeated with
  each extended checkpoint and otherwise identical arguments.
* `beyond`: both recipes with seed 2021 on the six held-out configurations and the four new networks,
  evaluated with Chronos-2 and TimesFM 2.5. The training prefixes of Bitbrains Fast (H), Bitbrains RND (H)
  and BizITObs L2C (H) admit no leakage-free training window with these settings; the trainer stops with
  that message, and the logs are part of the records.

The re-run published recipe reproduced the eight archived checkpoints bit for bit (identical SHA-256).
Fits were trained several at a time on one GPU, so wall-clock times in the logs are not timings of
isolated fits.
