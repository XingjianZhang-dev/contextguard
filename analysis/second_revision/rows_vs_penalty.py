#!/usr/bin/env python3
"""Rows versus penalty (Section 5.5, Supplementary Table S24).

The classical ridge estimator differs from ContextGuard in two ways: it estimates the covariance from
complete rows instead of all available pairs, and it validates its penalty instead of fixing 1e-3. On test
contexts with one channel removed over the whole context, the reconstruction error (weight one, channels
active under ContextGuard's gate, relative to the deployed fallback) is computed for

  contextguard    pairwise-complete rows, penalty 1e-3
  ridge_1e-3      complete rows, penalty 1e-3
  ridge           complete rows, validated penalty
  lw              Ledoit-Wolf, complete rows

so that ``rows = ridge_1e-3 / contextguard`` and ``penalty = ridge / ridge_1e-3`` multiply to the error of
validated ridge relative to ContextGuard. Needs the data of all 18 configurations.

Output: ``results/summaries/second_revision/rows_vs_penalty.json``.
"""

from __future__ import annotations

import math

import numpy as np
from shared import TAU, configurations, evaluator, geo, load_records, save, test_contexts

from contextguard.estimators import as_repair_inputs, ledoit_wolf_estimator, ridge_estimator
from contextguard.repair import repair
from contextguard.statistics import training_segments


def analyse(key: str) -> dict:
    records, horizon, windows = load_records(key)
    means, scales, mu, cov, gate, ends = evaluator().training_statistics(records, horizon, windows, TAU)
    fit_rows, _ = training_segments([r[:, :e].T for r, e in zip(records, ends)])
    validated = ridge_estimator(fit_rows)
    est = {
        "contextguard": (mu.astype(np.float64), cov.astype(np.float64)),
        "ridge_1e-3": as_repair_inputs(ridge_estimator(fit_rows, grid=(1e-3,))),
        "ridge": as_repair_inputs(validated),
        "lw": as_repair_inputs(ledoit_wolf_estimator(fit_rows)),
    }
    fit = np.concatenate(fit_rows, 0)
    ctx = test_contexts(records, horizon, windows, means, scales)
    natural = ~np.isfinite(ctx)
    x = np.where(natural, 0, ctx).astype(np.float32)
    n_channels = ctx.shape[2]
    ones = np.ones(n_channels, np.float32)
    err = {name: {} for name in est}
    for j in range(n_channels):
        keep = ~natural[:, :, j].all(1)
        if gate[j] <= 0 or not keep.any():
            continue
        xs, nat = x[keep], natural[keep]
        mask = nat.copy()
        mask[:, :, j] = True
        truth = ~nat[:, :, j]
        target = xs[:, :, j][truth]
        fallback = float(np.mean(target**2))
        for name, (m, c) in est.items():
            r = repair(xs, mask, "contextguard", np.asarray(m, np.float32), np.asarray(c, np.float32), ones)
            err[name][j] = float(np.mean((r[:, :, j][truth] - target) ** 2)) / fallback
    chans = list(err["contextguard"])
    ratio = lambda a, b: geo([err[a][j] / err[b][j] for j in chans])  # noqa: E731
    rows, penalty, total = (
        ratio("ridge_1e-3", "contextguard"),
        ratio("ridge", "ridge_1e-3"),
        ratio("ridge", "contextguard"),
    )
    return {
        "channels": n_channels,
        "active_channels": len(chans),
        "fit_missing_percent": float(100 * np.isnan(fit).mean()),
        "complete_fit_rows": int(np.isfinite(fit).all(1).sum()),
        "fit_rows": int(fit.shape[0]),
        "ridge_lambda": validated["ridge"],
        "rows": rows,
        "penalty": penalty,
        "ridge_vs_contextguard": total,
        "lw_vs_contextguard": ratio("lw", "contextguard"),
        "penalty_share": math.log(penalty) / math.log(total) if total >= 1.05 else None,
        "error_relative_to_fallback": err,
    }


def main() -> None:
    out = {}
    for key in configurations():
        out[key] = r = analyse(key)
        share = "--" if r["penalty_share"] is None else f"{r['penalty_share']:.2f}"
        print(
            f"{key:22s} C={r['channels']:2d} lambda={r['ridge_lambda']:g} rows {r['rows']:.3f} "
            f"penalty {r['penalty']:.3f} share {share}",
            flush=True,
        )
    save(out, "rows_vs_penalty.json")


if __name__ == "__main__":
    main()
