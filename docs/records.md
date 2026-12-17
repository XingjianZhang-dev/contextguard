# Run records

The run records are archived on Zenodo ([10.5281/zenodo.22124598](https://doi.org/10.5281/zenodo.22124598))
in six files, which `make records` downloads, verifies and unpacks into `records/`:

| File | Contents |
|---|---|
| `contextguard_records_v3.0.0.zip` | `original/` and `revision/`; unchanged since version 3.0.0 |
| `contextguard_records_v4.0.0_new_sources.zip` | `second_revision/`: `new_sources`, `new_sources_clean`, `evaluator_check` |
| `contextguard_records_v4.0.0_calibration_baseline.zip` | `second_revision/calibration_baseline` |
| `contextguard_records_v4.0.0_helix.zip` | `second_revision/`: `helix_budget`, `helix_beyond_primary` |
| `contextguard_records_v5.0.0_gate_variants_primary.zip` | `third_revision/gate_variants/primary` |
| `contextguard_records_v5.0.0_gate_variants_new_sources.zip` | `third_revision/gate_variants/`: `new_sources`, `cache_check` |

```
records/
  original/                      1,760 runs of the original study (Sections 5.1-5.4, 5.10-5.11)
    gift_sensor_v4_formal_test/  primary design: 320 runs, 160 paired cells
    gift_helix_formal_test/      trained HELIX imputer on the same cells
    ...                          severity, context, reliability, ablation, random, block, clean, reproduction
  revision/                      3,184 runs of the revision (Sections 5.5-5.8)
    primary/                     8 configurations x {Chronos-2, TimesFM 2.5} x 8 methods      1,280
    primary_clean/               clean-input reference for the recovered fraction                32
    heldout/                     6 hourly configurations x 3 forecasters x 5 methods (+native)  960
    heldout_clean/                                                                               36
    tirex/                       TiRex on the 8 primary configurations x 8 methods              640
    tirex_clean/                                                                                 16
    native/                      native missing-value input (Chronos-2, TiRex)                  220
    native_timesfm25.json        native missing-value input for TimesFM 2.5
  second_revision/               1,761 runs of the second revision (Sections 3.4, 5.2, 5.9, 5.11)
    new_sources/                 4 sensor networks x 3 forecasters: Appliances and Beijing PM2.5
                                 with 5 methods, Beijing PM10 and NO2 with topology and ContextGuard   420
    new_sources_clean/           clean-input reference                                                   24
    calibration_baseline/        every ContextGuard cell with the gate calibrated against the
                                 deployed fallback: primary/ 160, tirex/ 80, heldout/ 180,
                                 new_sources/ 120                                                       540
    helix_budget/                HELIX trained with 100 epochs on the 160 primary cells:
                                 extended_seed2021/, extended_seed2022/, extended_seed2023/             480
                                 published_rerun/: re-run published recipe on five archived cells         5
                                 training_logs/: 32 fits (published recipe and extended budget)
    helix_beyond_primary/        HELIX on 3 held-out configurations and the 4 sensor networks:
                                 published/ 140, extended/ 140                                          280
                                 training_logs/: 20 fits, 6 of them without training windows
    evaluator_check/             gpu_vs_cpu/: GPU repeats of runs computed on CPU                         8
                                 tirex_reference/: a TiRex cell of the revision on the new GPU            2
                                 original_evaluator/: ContextGuard with the original evaluator            2
  third_revision/                1,300 runs of the third revision (Sections 4.5, 5.3)
    gate_variants/               the two components of the gate on identical cells, Chronos-2 and
                                 TimesFM 2.5, 5 methods (topology, ungated, weight only, threshold
                                 only, gate): primary/ 800, new_sources/ 400                          1,200
                                 cache_check/: 100 primary runs without reuse of forecasts              100
```

Every cell of the corrupted sets is one (configuration, forecaster, severity in {1, 3}, fault seed in
201-205). Context length 512, up to 256 official test windows per configuration.

The second-revision runs were written on two machines. Machine-specific folder prefixes in their
manifests and training logs (`dataset_path`, `output`, `imputer_path`, file paths in log messages) were
replaced by paths relative to the repository root, in the layout used by `experiments/second_revision`;
nothing else in the records was edited. The Chronos-2 and TimesFM 2.5 runs on Appliances and Beijing PM2.5
were computed on CPU (`peak_cuda_memory_bytes` is 0), as were all runs of the third revision. A manifest of
the third revision also holds the two components of the gate (`gate_components`: `weight` and `threshold`
per channel).

## One run

Each run directory is named `<dataset>_<model>_<corruption>_<severity>_<method>_<seed>` and holds

* `manifest.json`: arguments, dataset fingerprint, model SHA-256, aggregate metrics (`mse`, `mae`,
  `quantile_loss`, `coverage80`, `width80`, `raw_mse`), training boundaries, timings, and the training
  statistics of every estimator: `gates` (per channel `a`, `I`, `g`, `n` for ContextGuard, the cross-fitted
  gate, ridge and Ledoit-Wolf), `ridge` (selected penalty and validation scores) and `lw` (shrinkage).
* `window_metrics.npz`: per-window losses (`mse`, `mae`, `quantile_loss`, `coverage80`, `width80`,
  `raw_mse`), per-window and per-channel losses (`pc_mse`, `pc_mae`, `pc_ql`), the failed-channel mask
  (`dropped`), natural missingness (`natural_any`), reconstruction errors of the failed coordinates for the
  method, the zero fallback and the pooled-mean fallback (`rec_method`, `rec_zero`, `rec_pooled`), and the
  window identity (`record_index`, `forecast_start`).

Losses are computed on standardized values (training mean and scale of each series); `raw_mse` is in
original units.

Runs written by the evaluator of the original study (the `original/` sets, the HELIX runs of the second
revision and `evaluator_check/original_evaluator`) are named with a trailing configuration hash where the
original study used one, and hold the arguments, hashes, aggregate metrics and per-window losses; HELIX
runs also record the checkpoint (`imputer_sha256`, `imputer_parameters`). A HELIX training log ends with
one JSON line that describes the fit (architecture, epochs, patience, seed, validation error, checkpoint
SHA-256).

## Method names

| Record name | Method in the paper |
|---|---|
| `topology` | topology-aware temporal repair (reference) |
| `contextguard_adaptive` | **ContextGuard** (gated) |
| `contextguard` | ContextGuard without the gate (weight one) |
| `contextguard_crossfit` | ContextGuard with the cross-fitted gate |
| `ridge_ungated`, `ridge_gated` | ridge-regression reconstruction without / with the gate |
| `lw_ungated`, `lw_gated` | Ledoit-Wolf reconstruction without / with the gate |
| `nan_native` | failed channel passed to the forecaster as missing values |
| `helix` | trained HELIX imputer (original study; the checkpoint is identified by `imputer_sha256`) |
| `contextguard_depcal` | ContextGuard with the gate calibrated against the deployed fallback (the alternative calibration of Section 3.4) |
| `contextguard_weight` | ContextGuard with the continuous weight only (no threshold; Section 5.3) |
| `contextguard_threshold` | ContextGuard with the threshold only (unit weight; Section 5.3) |

The names follow the original release, so that records of both studies can be joined directly.
