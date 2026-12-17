"""Paths and loaders shared by the third-revision analyses (re-exported from the second-revision helpers)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "second_revision"))
import shared as second  # noqa: E402,F401
from shared import (  # noqa: E402,F401
    CG,
    FORECASTERS,
    HELDOUT,
    LOSSES,
    NAMES,
    NEW_NAMES,
    PRIMARY,
    RECORDS,
    RESULTS,
    ROOT,
    TAU,
    TOPOLOGY,
    UNGATED,
    compare,
    configurations,
    effect,
    evaluator,
    geo,
    load_records,
    manifests,
    table,
    test_contexts,
    write_json,
)

THIRD = RECORDS / "third_revision"
SUMMARIES = RESULTS / "summaries" / "third_revision"
RIDGE = 1e-3
ALL_NAMES = {**NAMES, **NEW_NAMES}


def read(name: str) -> dict:
    import json

    return json.loads((SUMMARIES / name).read_text())


def save(obj, name: str) -> None:
    write_json(obj, SUMMARIES / name)
    print(f"wrote results/summaries/third_revision/{name}")


def calibration_rows(records, means, scales, ends) -> np.ndarray:
    """Calibration segment (last 20% of each thinned, standardized training prefix), as in the package."""
    rows = []
    for i, (target, end) in enumerate(zip(records, ends)):
        z = (target[:, :end].T.astype(np.float64) - means[i]) / scales[i]
        z = z[:: max(1, math.ceil(z.shape[0] / 10_000))]
        split = max(1, int(0.8 * z.shape[0]))
        if split < z.shape[0]:
            rows.append(z[split:])
    return np.concatenate(rows, 0)


def fit_rows(records, means, scales, ends) -> list:
    """Fit segments (first 80% of each thinned, standardized training prefix), one array per series."""
    rows = []
    for i, (target, end) in enumerate(zip(records, ends)):
        z = (target[:, :end].T.astype(np.float64) - means[i]) / scales[i]
        z = z[:: max(1, math.ceil(z.shape[0] / 10_000))]
        rows.append(z[: max(1, int(0.8 * z.shape[0]))])
    return rows


def statistics(key: str):
    """Records, standardization, pooled mean, stored covariance, published gate and calibration rows of one configuration."""
    records, horizon, windows = load_records(key)
    means, scales, mu, cov, gate, ends = evaluator().training_statistics(records, horizon, windows, TAU)
    return {
        "records": records,
        "horizon": horizon,
        "windows": windows,
        "means": means,
        "scales": scales,
        "mu": mu.astype(np.float64),
        "cov": cov.astype(np.float64),
        "gate": np.asarray(gate, dtype=np.float64),
        "ends": ends,
        "cal": calibration_rows(records, means, scales, ends),
    }


def test_rows(s: dict, context: int = 512, max_windows: int = 256) -> np.ndarray:
    """Standardized rows of the official test contexts, each time step once: ``(rows, channels)``."""
    desc = evaluator().descriptors_for_split(s["records"], s["horizon"], s["windows"], context, "test", max_windows)
    steps: dict = {}
    for ri, fs in desc:
        steps.setdefault(ri, set()).update(range(fs - context, fs))
    rows = []
    for ri, idx in sorted(steps.items()):
        t = np.asarray(sorted(idx))
        rows.append((s["records"][ri][:, t].T.astype(np.float64) - s["means"][ri]) / s["scales"][ri])
    return np.concatenate(rows, 0)
