#!/usr/bin/env python3
"""Third-revision evaluator: the two components of the gate as separate methods.

The gate of ContextGuard, ``g_j = a_j 1[I_j >= tau]`` (Eq. 5), combines a continuous weight and a threshold.
This evaluator adds the two single-component variants to ``experiments/evaluate.py``:

    contextguard_weight      g_j = a_j             (clipped calibration weight, no threshold)
    contextguard_threshold   g_j = 1[I_j >= tau]   (activation decision of the gate, unit weight)

Both keep the count rule of the calibration (no weight is estimated from fewer than max(32, 4C) rows).
Together with ``contextguard`` (weight one) and ``contextguard_adaptive`` (the method of the paper) they
form the 2 x 2 decomposition of Section 5.3.

Identical forecaster inputs are forecast once per process and reused. TimesFM 2.5 forecasts every series
on its own, so the unit is the series (every healthy channel of a window, and a failed channel whose repair
is the same under two variants); Chronos-2 reads the channels of a window jointly, so the unit is the batch
of repaired contexts (two variants coincide when their gates do). Set ``CONTEXTGUARD_SERIES_CACHE=0`` to
disable this.

Everything else is ``experiments/evaluate.py`` unchanged, and the command line is the same.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
import evaluate as ev  # noqa: E402

from contextguard.statistics import TAU  # noqa: E402

base = ev.base
_published_states = ev.estimator_states
_published_predictor = base.predictor_for


def estimator_states(records, prediction_length, windows):
    means, scales, pooled_mean, train_ends, states, shared = _published_states(records, prediction_length, windows)
    gate = shared["gates"]["contextguard"]
    a = np.asarray(gate["a"], dtype=np.float64)
    improvement = np.asarray(gate["I"], dtype=np.float64)
    active = np.nan_to_num(improvement, nan=-np.inf) >= TAU
    covariance = states["contextguard"][2]
    states["contextguard_weight"] = ("contextguard_adaptive", pooled_mean, covariance, a.astype(np.float32))
    states["contextguard_threshold"] = (
        "contextguard_adaptive",
        pooled_mean,
        covariance,
        active.astype(np.float32),
    )
    shared["gate_components"] = {
        "weight": a.tolist(),
        "threshold": active.astype(int).tolist(),
        "gate_equals_product": bool(np.allclose(a * active, np.asarray(gate["g"], dtype=np.float64), atol=1e-12)),
    }
    return means, scales, pooled_mean, train_ends, states, shared


class SeriesCache:
    """Forecast each distinct input series once (channel-independent forecasters only)."""

    def __init__(self, inner):
        self.inner, self.levels, self.store = inner, inner.levels, {}

    def predict(self, inputs: np.ndarray, horizon: int):
        b, length, c = inputs.shape
        flat = np.ascontiguousarray(inputs.transpose(0, 2, 1).reshape(b * c, length))
        keys = [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in flat]
        new = {}
        for i, k in enumerate(keys):
            if k not in self.store and k not in new:
                new[k] = i
        if new:
            point, quantiles = self.inner.predict(flat[list(new.values())][:, :, None], horizon)
            for n, k in enumerate(new):
                self.store[k] = (np.array(point[n, :, 0]), np.array(quantiles[n, :, 0]))
        point = np.stack([self.store[k][0] for k in keys]).reshape(b, c, horizon).transpose(0, 2, 1)
        quantiles = np.stack([self.store[k][1] for k in keys])
        return point, quantiles.reshape(b, c, horizon, -1).transpose(0, 2, 1, 3)


class BatchCache:
    """Forecast each distinct batch of repaired contexts once (forecasters that read the channels jointly)."""

    def __init__(self, inner):
        self.inner, self.levels, self.store = inner, inner.levels, {}

    def predict(self, inputs: np.ndarray, horizon: int):
        key = (horizon, inputs.shape, hashlib.blake2b(np.ascontiguousarray(inputs).tobytes(), digest_size=16).digest())
        if key not in self.store:
            point, quantiles = self.inner.predict(inputs, horizon)
            self.store[key] = (np.array(point), np.array(quantiles))
        point, quantiles = self.store[key]
        return point.copy(), quantiles.copy()


def predictor_for(ns):
    predictor = _published_predictor(ns)
    if os.environ.get("CONTEXTGUARD_SERIES_CACHE", "1") == "0":
        return predictor
    return SeriesCache(predictor) if ns.model == "timesfm25" else BatchCache(predictor)


ev.estimator_states = estimator_states
base.predictor_for = predictor_for
ev.METHODS = ev.METHODS + ("contextguard_weight", "contextguard_threshold")

if __name__ == "__main__":
    sys.argv[0] = str(EXPERIMENTS / "evaluate.py")
    raise SystemExit(ev.main())
