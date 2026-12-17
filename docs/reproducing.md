# Reproducing the paper

Every number, table and figure of the paper is produced by a script in this repository from the archived
run records. Section numbers refer to the manuscript of the third revision.

## Where each result comes from

| Paper item | Script | Output in `results/` |
|---|---|---|
| Fig. 1 (method) | `analysis/figures/fig1_method.py` | `figures/fig1_method.pdf` |
| Sections 5.1–5.4, 5.10–5.11 (original study: primary effect, HELIX, ablation, gate sensitivity, severity, context length, safety, runtime) | audit programs in `experiments/original/scripts/`, run by `analysis/original_study.py` | `summaries/original/*.json`, `summaries/severity_and_boundary.csv`, `summaries/context_sensitivity.csv` |
| Fig. 2 (primary result) | `analysis/figures/figures.py` | `figures/fig2_primary.pdf` |
| Section 5.5, estimators table (Table 3), Fig. 3 | `analysis/estimators.py` | `summaries/estimators.json`, `tables/table_estimators.tex`, `figures/fig3_estimators_gate.pdf` |
| Section 5.6, gate table (Table S14; test ratios against the deployed fallback) | `analysis/gate_validation.py` | `summaries/gate_validation.json`, `tables/table_s_gate.tex` |
| Section 5.7, recovery table (Table 4), Fig. 4, channel table (Table S15) | `analysis/determinants.py`, `analysis/test_context_consistency.py` | `summaries/determinants.json`, `summaries/test_context_consistency.json`, `tables/table_recovery.tex`, `tables/table_s_channels.tex`, `figures/fig4_determinants.pdf` |
| Section 5.8, breadth table (Table 5), Fig. 5C | `analysis/breadth.py`, `experiments/check_native_timesfm.py` | `summaries/breadth.json`, `summaries/native_timesfm25.json`, `tables/table_breadth.tex`, `figures/fig5_robustness_native.pdf` |
| Section 5.2, extended HELIX budget (rows of Table 2, Table S22, Fig. S7) and HELIX beyond the primary configurations (Table S25) | `analysis/second_revision/helix_budget.py`, `figure_s7.py` | `summaries/second_revision/helix_budget.json`, `tables/table_s_helix_budget.tex`, `tables/table_s_helix_new.tex`, `figures/figS7_helix_curves.pdf` |
| Section 5.3, gate by population (Table S16); Section 5.5, estimators by dataset (Table S18); Section 5.11, healthy channels (Table S19) | `analysis/second_revision/reanalyses.py` | `summaries/second_revision/reanalyses.json`, `tables/table_s_population.tex`, `tables/table_s_estimators.tex`, `tables/table_s_healthy.tex` |
| Sections 3.3–3.4, calibration baseline and the alternative calibration against the deployed fallback (Tables S17, S23) | `analysis/second_revision/calibration_baseline.py`, `calibration_equivalence.py` | `summaries/second_revision/calibration_baseline.json`, `calibration_equivalence.json`, `tables/table_s_baseline.tex`, `tables/table_s_depcal.tex` |
| Section 5.5, reconstruction accuracy of the estimators and rows versus penalty (Tables S18, S24) | `analysis/second_revision/reconstruction.py`, `rows_vs_penalty.py` | `summaries/second_revision/reconstruction.json`, `rows_vs_penalty.json`, `tables/table_s_rowspenalty.tex` |
| Section 5.9, new data sources (Table 6, Tables S20, S21) | `analysis/second_revision/new_sources.py`, `reconstruction.py` | `summaries/second_revision/new_sources.json`, `tables/table_newsources.tex`, `tables/table_s_newsources.tex`, `tables/table_s_newsources_est.tex` |
| Section 4.5, agreement of the second-revision runs with their references | `analysis/second_revision/evaluator_checks.py` | `summaries/second_revision/evaluator_checks.json` |
| Section 3.4, Proposition 3 for the calibration as used (Table S26) | `analysis/third_revision/deployed_guarantee.py` | `summaries/third_revision/deployed_guarantee.json`, `tables/table_s_deployed.tex` |
| Section 5.3, weight and threshold (Tables S27, S28); Section 4.5, agreement with the archive | `analysis/third_revision/gate_variants.py` | `summaries/third_revision/gate_variants.json`, `tables/table_s_components.tex`, `tables/table_s_components_ds.tex` |
| Section 5.6, combinations of failed channels (Table S29) | `analysis/third_revision/failure_combinations.py` | `summaries/third_revision/failure_combinations.json`, `tables/table_s_combinations.tex` |
| Section 3.2, numerical diagnostics of the pairwise covariance (Table S30); Section 3.5, cost of the fit | `analysis/third_revision/covariance_stability.py`, `fit_cost.py` | `summaries/third_revision/covariance_stability.json`, `fit_cost.json`, `tables/table_s_covariance.tex` |
| Fig. 5A–B | `analysis/figures/figures.py` | `figures/fig5_robustness_native.pdf` |
| Holm-adjusted tests (Table S13) | `analysis/tables.py` | `tables/table_s_holm.tex` |
| Agreement of the revision reruns with the original records (supplement) | `analysis/hardware_consistency.py` | `summaries/hardware_consistency.json` |
| Graphical abstract | `analysis/figures/graphical_abstract.py` (needs data, Chronos-2 and a GPU) | `figures/graphical_abstract.pdf` |

`tests/test_results.py`, `tests/test_second_revision.py` and `tests/test_third_revision.py` check the headline numbers of the paper against
the summaries, and `tests/test_records.py` checks the summaries and the package against the run records
and the data.

## Level 1: tables and figures (seconds)

```bash
pip install -e ".[analysis,test]"
make tables figures
```

## Level 2: summaries from the run records (about 20 minutes, CPU only)

```bash
make records        # downloads the four record files from Zenodo and verifies their checksums
make summaries second-revision tables figures
make test
```

Two targets work on the data instead of the run records and need PyTorch to be installed (a CPU build is
enough), because they call the data functions of the original evaluator:

* `make consistency` recomputes the test-context consistency (Section 5.7). It needs the GIFT-Eval data,
  which `python experiments/download_assets.py` downloads and verifies.
* `make second-revision-data` recomputes the calibration baseline, the reconstruction accuracy of the
  estimators and the rows-versus-penalty decomposition (about 15 minutes). It additionally needs the four
  new sensor networks, which `python experiments/second_revision/build_new_sources.py` builds from the UCI
  archives and verifies.

## Level 3: full rerun

Requires an NVIDIA GPU with CUDA 12.8 and [uv](https://github.com/astral-sh/uv).

```bash
experiments/setup_env.sh                 # .venv (Chronos-2, TimesFM 2.5) and .venv-tirex (TiRex)
.venv/bin/python experiments/download_assets.py
experiments/run_revision.sh all          # 3,184 runs into logs/revision/
.venv/bin/python experiments/check_native_timesfm.py
```

Each run takes about 1.5 GB of GPU memory, and all runs are independent and resumable, so sets can be
distributed across processes or machines (`PARALLEL=1`).

The second revision is rerun with

```bash
.venv/bin/python experiments/second_revision/build_new_sources.py
bash experiments/second_revision/run_second_revision.sh all     # 996 runs into logs/second_revision/
bash experiments/second_revision/run_helix.sh budget            # 32 HELIX fits, 485 runs
bash experiments/second_revision/run_helix.sh beyond            # 14 HELIX fits, 280 runs
```

([experiments/second_revision/README.md](../experiments/second_revision/README.md) describes each set.)

The third revision is rerun with

```bash
bash experiments/third_revision/run_third_revision.sh all       # 1,200 runs into logs/third_revision/
```

([experiments/third_revision/README.md](../experiments/third_revision/README.md); these runs were computed on CPU.)

The original study is rerun with the matrix runner of the original release, for example

```bash
.venv/bin/python experiments/original/scripts/run_gift_matrix.py --resume \
    --config experiments/original/configs/gift_sensor_v4_formal_test.json
```

Reruns are written to `logs/revision/<set>`, `logs/second_revision/<set>`, `logs/third_revision/<set>` and
`logs/original/<experiment>`,
the same layout as `records/`, so `CONTEXTGUARD_RECORDS=logs make summaries` analyses a fresh rerun instead
of the archive.

## Determinism

The corruption of every window depends only on the fault seed and the global window index, so results
do not depend on batch size or on how runs are distributed. All statistics use fixed seeds (bootstrap
seed 260827, 20,000 replicates). Forecasts are deterministic up to floating-point differences between
GPU architectures, which are below 10⁻⁴ relative for every reported metric of the original study and the
revision (below 5 × 10⁻⁴ for TiRex between the GPUs of the revision and the second revision).
