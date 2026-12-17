# Experiments of the third revision

The third revision adds one forecasting set and four analyses of the training data. Nothing in the method
changes, and every earlier record is used as archived.

| Step | Command | Runs |
|---|---|---:|
| Components of the gate (forecasting) | `bash experiments/third_revision/run_third_revision.sh all` | 1,200 |
| Analyses of the records | `make third-revision` | – |
| Analyses of the data (needs the data and PyTorch) | `make third-revision-data` | – |

## Components of the gate (`run_third_revision.sh`, `evaluate_gate_variants.py`)

The gate `g_j = a_j 1[I_j >= tau]` combines a continuous weight and a threshold. `evaluate_gate_variants.py`
adds the two single-component variants to the revision evaluator as methods `contextguard_weight`
(`g_j = a_j`) and `contextguard_threshold` (`g_j = 1[I_j >= tau]`). With `contextguard` (weight one) and
`contextguard_adaptive` (the method) they form a 2 x 2 design, run together with `topology` on

* `primary`: the eight primary configurations with Chronos-2 and TimesFM 2.5 (160 cells, 800 runs);
* `new_sources`: the four sensor networks with the same two forecasters (80 cells, 400 runs).

Every cell is one (configuration, forecaster, severity in {1, 3}, fault seed in 201-205), as in the earlier
sets. The ungated, gated and topology runs repeat archived cells, so the set is self-contained and its
agreement with the archive is part of the analysis (`gate_variants.json`, key `checks`).

The archived runs were computed on CPU (two cores) with the pinned environment of `experiments/setup_env.sh`
and the CPU build of PyTorch 2.8.0; the forecaster and the repair were placed on the CPU by replacing
`"cuda"` with `"cpu"` in `experiments/evaluate.py` and `experiments/original/scripts/run_gift_fault_eval.py`
(`peak_cuda_memory_bytes` is 0 in these manifests). The five methods of a cell share most of their inputs,
so the evaluator forecasts each distinct input once per process and reuses the forecast: per series for
TimesFM 2.5, which forecasts each series on its own, and per batch for Chronos-2. `cache_check/` holds 100
runs computed without this reuse (`CONTEXTGUARD_SERIES_CACHE=0`: ETT1 with TimesFM 2.5 and Bitbrains Fast with
Chronos-2), which agree with the runs of `primary/` exactly.

## Analyses

| Script (`analysis/third_revision/`) | Needs | Output (`results/summaries/third_revision/`) |
|---|---|---|
| `gate_variants.py` | records | `gate_variants.json`: the four variants against topology and against each other, by severity, forecaster and dataset; reconstruction error per channel group; checks against the archive |
| `deployed_guarantee.py` | data | `deployed_guarantee.json`: both sides of the identity of Proposition 3 and the reduction `D_j` of the deployed fallback's calibration error for every channel |
| `failure_combinations.py` | data, records | `failure_combinations.json`: fixed gate and set-specific gate under random sets of failed channels |
| `covariance_stability.py` | data | `covariance_stability.json`: eigenvalues, condition numbers, residuals, precision and the effect of a positive semidefinite projection |
| `fit_cost.py` | data | `fit_cost.json`: number of fitted statistics and CPU time of the fit |
| `tables.py` | summaries | `results/tables/table_s_deployed.tex`, `table_s_components.tex`, `table_s_components_ds.tex`, `table_s_combinations.tex`, `table_s_covariance.tex` |
