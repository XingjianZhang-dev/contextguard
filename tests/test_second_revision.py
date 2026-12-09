"""The released summaries contain the numbers of the second revision, and they agree with the run records
(record-level checks are skipped when the records have not been downloaded)."""

import csv
import json

import pytest
from conftest import ROOT

SUMMARIES = ROOT / "results" / "summaries" / "second_revision"
RECORDS = ROOT / "records" / "second_revision"
needs_records = pytest.mark.skipif(not RECORDS.is_dir(), reason="run scripts/fetch_records.sh first")


def load(name):
    return json.loads((SUMMARIES / name).read_text())


def test_gate_by_population_and_classical_estimators():
    r = load("reanalyses.json")
    pop = r["populations"]
    assert [pop[k]["mse"]["ungated_vs_topology"]["change"] for k in ("severity1", "severity3", "all")] == [
        -34.20,
        -38.58,
        -36.43,
    ]
    assert [pop[k]["mse"]["gated_vs_topology"]["change"] for k in ("severity1", "severity3", "all")] == [
        -35.61,
        -40.08,
        -37.89,
    ]
    for k in ("severity1", "severity3", "all"):
        for loss in ("mse", "mae", "quantile_loss"):
            assert pop[k][loss]["gated_vs_ungated"]["change"] < 0
    by_dataset = pop["gated_vs_ungated_mse_by_dataset"].values()
    assert (max(by_dataset), min(by_dataset)) == (0.0, -9.73)
    u = r["ungated_classical"]
    assert (u["ridge_ungated"]["change"], u["ridge_ungated"]["ci"]) == (-5.06, [-10.76, -0.68])
    assert (u["lw_ungated"]["change"], u["lw_ungated"]["ci"]) == (-3.60, [-6.89, -0.63])
    jena = r["estimators_by_dataset"]["primary"]["datasets"]["jena_10T"]
    assert (jena["ridge_gated"], jena["lw_gated"], jena["ridge_lambda"]) == (-20.74, -9.70, 0.1)


def test_healthy_channels():
    h = load("reanalyses.json")["healthy_channels"]
    assert (h["primary"]["chronos2"]["mse"]["change"], h["primary"]["chronos2"]["mse"]["ci"]) == (-1.12, [-3.08, 0.94])
    assert h["primary"]["timesfm25"]["mse"]["ties"] == 70 and h["tirex"]["tirex"]["mse"]["ties"] == 70
    assert h["heldout"]["timesfm25"]["mse"]["ties"] == 40 and h["heldout"]["tirex"]["mse"]["ties"] == 40
    beijing = load("new_sources.json")["healthy_channels"]
    assert beijing["uci_beijing_pm25_H|chronos2|severity1"]["dropout_effect_percent"] == 74.6
    assert beijing["uci_beijing_pm25_H|chronos2|severity3"]["dropout_effect_percent"] == 138.1
    assert beijing["uci_beijing_pm25_H|timesfm25"]["identical_outside_natural_gaps"]


def test_calibration_baseline_and_deployed_fallback():
    s = load("calibration_baseline.json")["summary"]
    assert (s["configurations"], s["channels"], s["decisions_agree"]) == (16, 135, 135)
    assert round(s["median_abs_mu_primary"], 3) == 0.047 and round(s["max_abs_mu_primary"], 2) == 0.27
    assert round(s["max_abs_weight_difference_primary"], 3) == 0.019
    assert round(s["max_abs_weight_difference_other"], 3) == 0.115
    assert round(s["max_deployed_error_ratio"], 2) == 0.94
    e = load("calibration_equivalence.json")
    assert e["runs"] == 540 and e["activation_decisions_identical_in_all_runs"]
    assert [e["sets"][k]["cells"] for k in ("primary", "tirex", "heldout", "new_sources")] == [160, 80, 180, 120]
    assert e["max_abs_set_mse_change"] <= 0.25 and round(e["max_abs_configuration_mse_change"], 2) == 1.42


def test_reconstruction_and_rows_versus_penalty():
    rec = load("reconstruction.json")
    jena = rec["jena_10T"]["relative_to_contextguard"]
    assert [round(jena[k], 1) for k in ("ridge", "lw")] == [10.4, 4.0]
    assert round(jena["contextguard_lambda0.1"], 2) == 10.41
    assert round(rec["ett2_H"]["relative_to_contextguard"]["contextguard_lambda1"], 2) == 2.23
    a, b = rec["uci_appliances_10T"], rec["uci_beijing_pm25_H"]
    assert (a["active_better_than_fallback"], a["active"], round(a["geometric_ratio_active"], 3)) == (23, 24, 0.055)
    assert (b["active_better_than_fallback"], b["active"], round(b["geometric_ratio_active"], 3)) == (12, 12, 0.068)
    assert not a["closed_channels_not_identical_to_fallback"] and not b["closed_channels_not_identical_to_fallback"]
    rows = load("rows_vs_penalty.json")
    assert len(rows) == 18
    assert round(100 * max(abs(1 - r["rows"]) for r in rows.values()), 1) == 1.4
    shares = {k: r["penalty_share"] for k, r in rows.items() if r["penalty_share"] is not None}
    assert sorted(shares) == ["ett2_15T", "ett2_H", "jena_10T", "jena_H", "uci_appliances_10T"]
    assert all(round(v, 2) == 1.0 for v in shares.values())


def test_new_data_sources():
    n = load("new_sources.json")
    assert n["summary"]["all_four"] == {"cells": 120, "cells_won": 120}
    assert n["summary"]["first_two"]["cells_won"] == 60 and n["summary"]["first_two"]["sign_test_p"] < 1e-15
    f = n["forecast"]
    assert [f[f"uci_appliances_10T|{m}"]["mse"]["change"] for m in ("chronos2", "timesfm25", "tirex")] == [
        -55.86,
        -54.07,
        -53.86,
    ]
    assert [f[f"uci_beijing_pm25_H|{m}"]["mse"]["change"] for m in ("chronos2", "timesfm25", "tirex")] == [
        -63.41,
        -26.35,
        -34.58,
    ]
    for loss in ("mse", "mae", "quantile_loss"):
        assert all(v[loss]["wins"] == 10 for k, v in f.items() if k.startswith(("uci_appliances", "uci_beijing_pm25")))
    g = n["gates"]
    assert (g["uci_appliances_10T"]["active"], g["uci_beijing_pm25_H"]["active"]) == (24, 12)
    closed = {c: i for c, i, w in zip(*(g["uci_appliances_10T"][k] for k in ("channels", "I", "g"))) if w == 0}
    assert {c: round(i, 3) for c, i in closed.items()} == {"Windspeed": 0.030, "Visibility": 0.024, "rv1": 0.0}
    assert [
        n["estimators"][f"uci_appliances_10T|{m}|contextguard"]["change"] for m in ("chronos2", "timesfm25", "tirex")
    ] == [
        -5.45,
        -4.63,
        -4.51,
    ]


def test_helix_training_budget():
    h = load("helix_budget.json")
    assert (
        all(h["reproduction"]["checkpoints_identical"].values())
        and len(h["reproduction"]["checkpoints_identical"]) == 8
    )
    assert h["reproduction"]["max_relative_metric_difference"] == 0
    c = h["comparisons"]
    assert [c[f"extended_seed{s}"]["mse"]["change"] for s in (2021, 2022, 2023)] == [-11.53, -13.00, -9.54]
    assert all(
        c[f"extended_seed{s}"]["mse"]["ci"][1] < 0 and c[f"extended_seed{s}"]["mse"]["n"] == 160
        for s in (2021, 2022, 2023)
    )
    assert sorted(c[f"extended_seed{s}"]["mse"]["wins"] for s in (2021, 2022, 2023)) == [112, 116, 121]
    assert c["published"]["mse"]["change"] == -19.12
    assert sum(v["ratio"] < 0.9 for v in h["validation"].values()) == 7
    assert (h["extended_fits"]["fits"], h["extended_fits"]["stopped_before_the_epoch_limit"]) == (24, 16)
    b = h["beyond_primary"]["sets"]
    new, held = b["new_sources"]["extended"]["mse"], b["heldout"]["extended"]["mse"]
    assert (new["change"], new["ci"], new["wins"], new["n"]) == (-17.88, [-39.8, -1.27], 67, 80)
    assert (held["change"], held["wins"], held["n"]) == (-25.02, 60, 60)
    assert len(h["beyond_primary"]["heldout_without_training_windows"]) == 3


def test_evaluator_checks():
    e = load("evaluator_checks.json")
    assert e["gpu_vs_cpu"]["max_relative_difference"] < 1e-6
    assert e["original_evaluator"]["max_relative_difference"] < 1e-6
    assert e["tirex_reference"]["max_relative_difference"] < 5e-4


@needs_records
def test_cell_table_matches_the_manifests():
    rows = list(csv.DictReader(open(ROOT / "results" / "cells" / "second_revision.csv")))
    manifests = sorted(RECORDS.glob("**/manifest.json"))
    assert len(manifests) == len(rows) == 1761
    index = {(r["set"], r["model"], r["severity"], r["seed"], r["method"], r["dataset_fingerprint"]): r for r in rows}
    for path in manifests:
        j = json.loads(path.read_text())
        a = j["args"]
        key = (str(path.parent.parent.relative_to(RECORDS)), a["model"], str(a["severity"]), str(a["corruption_seed"]),
               a["repair"], j["dataset_fingerprint"])  # fmt: skip
        assert float(index[key]["mse"]) == j["metrics"]["mse"]


@needs_records
def test_new_source_runs_carry_the_recorded_fingerprints():
    sources = json.loads((ROOT / "experiments" / "configs" / "new_sources.json").read_text())["configurations"]
    for path in sorted((RECORDS / "new_sources").glob("*/manifest.json")):
        j = json.loads(path.read_text())
        assert j["dataset_fingerprint"] == sources[j["args"]["dataset_key"]]["fingerprint"]
