#!/usr/bin/env python3
"""What ContextGuard estimates from historical data, and what the estimation costs (Section 3.5).

For every configuration: the number of fitted statistics (``C`` means, ``C (C + 1) / 2`` covariance entries and
``C`` gate weights, besides the per-series standardization constants), the number of training rows used, and the
CPU time of the complete fit (standardization, pooled moments and calibration; process time of one thread, median
of three repetitions).

Output: ``results/summaries/third_revision/fit_cost.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time  # noqa: E402

import numpy as np  # noqa: E402
from helpers import ALL_NAMES, TAU, configurations, evaluator, load_records, save  # noqa: E402

REPEATS = 3


def main() -> None:
    base = evaluator()
    out = {"configurations": {}, "repeats": REPEATS}
    for key in configurations():
        records, horizon, windows = load_records(key)
        seconds = []
        for _ in range(REPEATS):
            start = time.process_time()
            means, scales, mu, cov, gate, ends = base.training_statistics(records, horizon, windows, TAU)
            seconds.append(time.process_time() - start)
        c = int(cov.shape[0])
        rows = int(sum(min(e, 10_000) if e > 10_000 else e for e in ends))
        out["configurations"][key] = d = {
            "channels": c,
            "series": len(records),
            "fitted_statistics": c * (c + 5) // 2,
            "standardization_constants": 2 * c * len(records),
            "training_rows_before_thinning": int(sum(ends)),
            "cpu_seconds": float(np.median(seconds)),
        }
        print(f"{ALL_NAMES.get(key, key):20s} C={c:2d} series={len(records):5d} statistics={d['fitted_statistics']:4d} "
              f"rows={d['training_rows_before_thinning']:9d} cpu {d['cpu_seconds']:.3f} s", flush=True)
        del rows
    t = [d["cpu_seconds"] for d in out["configurations"].values()]
    out["summary"] = {"median_cpu_seconds": float(np.median(t)), "max_cpu_seconds": max(t), "min_cpu_seconds": min(t),
                      "total_cpu_seconds": float(sum(t))}
    print(out["summary"])
    save(out, "fit_cost.json")


if __name__ == "__main__":
    main()
