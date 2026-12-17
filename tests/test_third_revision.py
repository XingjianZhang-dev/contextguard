"""The released summaries contain the numbers of the third revision (record-level checks are skipped when the
records have not been downloaded)."""

import json

import numpy as np
import pytest
from conftest import ROOT

SUMMARIES = ROOT / "results" / "summaries" / "third_revision"
RECORDS = ROOT / "records" / "third_revision"
needs_records = pytest.mark.skipif(not RECORDS.is_dir(), reason="run scripts/fetch_records.sh first")


def load(name):
    return json.loads((SUMMARIES / name).read_text())


def test_proposition_3_on_every_channel():
    d = load("deployed_guarantee.json")
    s = d["summary"]
    assert (s["configurations"], s["channels"], s["active"]) == (18, 159, 146)
    assert s["max_identity_error"] < 1e-12
    active = [c for v in d["configurations"].values() for c in v["per_channel"] if c and c["g"] > 0]
    reduction = np.array([c["deployed_reduction"] for c in active])
    improvement = np.array([c["I"] for c in active])
    assert (reduction >= 0.05).all()
    assert (round(float(reduction.min()), 3), round(float(np.median(reduction)), 2)) == (0.060, 0.92)
    gap = np.abs(reduction - improvement)
    assert (int((gap <= 0.01).sum()), int((gap <= 0.05).sum()), round(float(gap.max()), 2)) == (125, 141, 0.19)


def test_components_of_the_gate():
    g = load("gate_variants.json")
    p = g["sets"]["primary"]
    assert p["cells"] == 160 and p["checks"]["passed"] and p["checks"]["max_relative_difference"] <= 5e-6
    assert p["checks"]["gate_vectors_equal_archive"] == p["checks"]["gate_vectors_compared"] == 16
    assert [p["pooled"]["against_topology"][k]["mse"]["change"] for k in "UWTG"] == [-36.43, -37.88, -38.02, -37.89]
    c = p["pooled"]["contrasts"]
    assert (c["W-U"]["mse"]["change"], c["W-U"]["mse"]["ci"]) == (-2.28, [-4.79, -0.41])
    assert (c["T-U"]["mse"]["change"], c["T-U"]["mse"]["ci"]) == (-2.50, [-5.58, -0.08])
    assert (c["G-U"]["mse"]["change"], c["G-U"]["mse"]["ci"]) == (-2.30, [-4.82, -0.39])
    assert (c["G-W"]["mse"]["change"], c["G-W"]["mse"]["ci"]) == (-0.01, [-0.12, 0.06])
    assert (c["G-T"]["mse"]["change"], c["G-T"]["mse"]["ci"]) == (0.21, [-0.58, 1.16])
    r = p["reconstruction"]
    assert round(r["closed"]["U"]["geometric_mean_ratio"], 1) == 3.3 and r["closed"]["U"]["channels"] == 5
    assert (r["active"]["T"]["worse_than_fallback"], r["active"]["G"]["worse_than_fallback"]) == (3, 2)
    assert g["cache_check"]["max_relative_difference"] == 0.0


def test_fixed_gate_under_combinations_of_failed_channels():
    b = load("failure_combinations.json")
    share = lambda group, size: round(  # noqa: E731
        100 * b["pooled"][group]["by_size"][size]["test_fixed_beats_fallback"] / b["pooled"][group]["by_size"][size]["active_pairs"], 1
    )
    assert [share("primary", k) for k in ("1", "2", "C/4", "C/2", "3C/4", "C-1")] == [100.0, 97.8, 100.0, 90.8, 93.4, 56.0]
    assert [share("heldout", k) for k in ("1", "2", "C/4", "C/2")] == [100.0, 96.4, 92.8, 88.0]
    assert [share("new_sources", k) for k in ("1", "2", "C/4", "C/2")] == [100.0, 100.0, 99.0, 97.2]
    regret = [b["pooled"][g]["by_size"][k]["test_regret"] for g in ("primary", "heldout", "new_sources") for k in ("1", "2", "C/4", "C/2")]
    assert max(regret) < 1.10
    e = b["experiment_patterns"]
    assert [(e[g]["3"]["better_than_fallback"], e[g]["3"]["active_channels"]) for g in ("primary", "heldout", "new_sources")] == [
        (43, 45),
        (37, 41),
        (58, 60),
    ]


def test_pairwise_covariance_diagnostics_and_fit_cost():
    c = load("covariance_stability.json")["summary"]
    assert (c["configurations"], c["positive_definite"], c["with_natural_missingness"]) == (18, 18, 9)
    assert c["min_eigenvalue_pairwise"] > 0 and c["max_condition_number"] <= 1.0e4
    assert c["max_solve_residual"] < 1e-14 and c["single_vs_double_max_relative_difference"] < 1.1e-4
    assert c["psd_decisions_identical"] == 18
    f = load("fit_cost.json")["configurations"]
    assert (min(v["fitted_statistics"] for v in f.values()), max(v["fitted_statistics"] for v in f.values())) == (7, 432)
    assert max(v["cpu_seconds"] for v in f.values()) < 0.5


@needs_records
def test_the_gate_variants_repeat_the_archived_cells():
    old = {}
    for path in sorted((ROOT / "records" / "revision" / "primary").glob("*/manifest.json")):
        j = json.loads(path.read_text())
        a = j["args"]
        old[(a["dataset_key"], a["model"], a["severity"], a["corruption_seed"], a["repair"])] = j["metrics"]["mse"]
    new = sorted((RECORDS / "gate_variants" / "primary").glob("*/manifest.json"))
    assert len(new) == 800
    compared = 0
    for path in new:
        j = json.loads(path.read_text())
        a = j["args"]
        key = (a["dataset_key"], a["model"], a["severity"], a["corruption_seed"], a["repair"])
        if key in old:
            assert abs(j["metrics"]["mse"] - old[key]) <= 5e-6 * old[key]
            compared += 1
    assert compared == 480
