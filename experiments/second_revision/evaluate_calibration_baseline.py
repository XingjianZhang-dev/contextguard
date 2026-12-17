#!/usr/bin/env python3
"""Revision evaluator with one additional method, ``contextguard_depcal``: ContextGuard with the gate
calibrated against the deployed complete-outage fallback (zero after standardization; the alternative calibration of Section 3.4),

    calibrate(calibration_rows, conditional_predictor(mu, Sigma), zeros)

instead of the fit-segment mean. Everything else is ``experiments/evaluate.py`` unchanged, and the command
line is the same. Each manifest also records the gate quantities of the new calibration
(``gates.contextguard_depcal``) and whether it makes the same activation decisions as the published gate
(``depcal_decisions_identical``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
import evaluate as ev  # noqa: E402

from contextguard.statistics import calibrate, conditional_predictor, training_segments  # noqa: E402

_published = ev.estimator_states


def estimator_states(records, prediction_length, windows):
    means, scales, pooled_mean, train_ends, states, shared = _published(records, prediction_length, windows)
    _, cal_rows = training_segments([r[:, :e].T for r, e in zip(records, train_ends)])
    pm, cov = pooled_mean.astype(np.float64), states["contextguard"][2].astype(np.float64)
    dep = calibrate(cal_rows, conditional_predictor(pm, cov), np.zeros_like(pm))
    g_published = np.asarray(shared["gates"]["contextguard"]["g"])
    shared["gates"]["contextguard_depcal"] = {k: np.asarray(v).tolist() for k, v in dep.items()}
    shared["depcal_decisions_identical"] = bool(np.array_equal(g_published > 0, np.asarray(dep["g"]) > 0))
    states["contextguard_depcal"] = (
        "contextguard_adaptive",
        pooled_mean,
        states["contextguard"][2],
        np.asarray(dep["g"], np.float32),
    )
    return means, scales, pooled_mean, train_ends, states, shared


ev.estimator_states = estimator_states
ev.METHODS = ev.METHODS + ("contextguard_depcal",)

if __name__ == "__main__":
    sys.argv[0] = str(EXPERIMENTS / "evaluate.py")
    raise SystemExit(ev.main())
