#!/usr/bin/env python3
"""Reconstruction accuracy of the gated estimators on test contexts (Sections 5.5 and 5.9; Supplementary
Tables S17, S18, S20 and S21).

For every configuration and every channel ``j``, channel ``j`` is removed over the whole 512-step context
of every official test window (all other channels as observed, natural gaps kept) and repaired exactly as
deployed (``contextguard.repair.repair``, complete-outage branch). The error is the mean squared error on
the true values of ``j`` in standardized units. Estimators, each with its own calibration gate:

  contextguard            pairwise-complete covariance, penalty 1e-3 (the method of the paper)
  ridge                   ridge regression with the chronologically validated penalty, complete rows
  lw                      Ledoit-Wolf covariance, complete rows
  contextguard_lambda*    ContextGuard's covariance with larger fixed penalties (1e-2, 1e-1, 1)
  fallback                the deployed complete-outage fallback (topology repair of a channel without anchor)

No forecaster is involved. Needs the data of the 14 GIFT-Eval configurations and of the two new networks
of the pre-specified test.

Output: ``results/summaries/second_revision/reconstruction.json``.
"""

from __future__ import annotations

import numpy as np
from shared import FIRST_TWO, NEW_SOURCES, TAU, configurations, evaluator, geo, load_records, save, test_contexts

from contextguard.estimators import as_repair_inputs, gated, ledoit_wolf_estimator, ridge_estimator
from contextguard.repair import repair
from contextguard.statistics import RIDGE, calibrate, conditional_predictor, training_segments

LAMBDAS = (1e-2, 1e-1, 1.0)


def estimators(records, horizon, windows):
    """``{name: (mean, covariance, gate)}`` in the form the repair takes, and the standardization."""
    means, scales, mu, cov, gate, ends = evaluator().training_statistics(records, horizon, windows, TAU)
    fit_rows, cal_rows = training_segments([r[:, :e].T for r, e in zip(records, ends)])
    mu64, cov64 = mu.astype(np.float64), cov.astype(np.float64)
    est = {"contextguard": (mu, cov, gate)}
    for lam in LAMBDAS:
        g = calibrate(cal_rows, conditional_predictor(mu64, cov64, lam), mu64)["g"]
        shifted = (cov64 + (lam - RIDGE) * np.eye(len(mu))).astype(np.float32)  # the repair adds RIDGE itself
        est[f"contextguard_lambda{lam:g}"] = (mu, shifted, np.asarray(g, np.float32))
    for name, fit in (("ridge", ridge_estimator), ("lw", ledoit_wolf_estimator)):
        e = fit(fit_rows)
        m, c = as_repair_inputs(e)
        est[name] = (m, c, np.asarray(gated(e, cal_rows)["g"], np.float32))
    return means, scales, est


def per_channel_error(ctx: np.ndarray, est: dict) -> tuple[dict, list]:
    natural = ~np.isfinite(ctx)
    x = np.where(natural, 0.0, ctx).astype(np.float32)
    gate = est["contextguard"][2]
    out = {name: {} for name in ("fallback", *est)}
    not_identical = []
    for j in range(ctx.shape[2]):
        keep = ~natural[:, :, j].all(1)
        if not keep.any():
            continue
        xs, nat = x[keep], natural[keep]
        mask = nat.copy()
        mask[:, :, j] = True
        truth = ~nat[:, :, j]
        target = xs[:, :, j][truth]
        fallback = repair(xs, mask, "topology")
        out["fallback"][j] = float(np.mean((fallback[:, :, j][truth] - target) ** 2))
        for name, (m, c, g) in est.items():
            r = repair(xs, mask, "contextguard", m, c, g)
            out[name][j] = float(np.mean((r[:, :, j][truth] - target) ** 2))
            if name == "contextguard" and gate[j] == 0 and not np.array_equal(r[:, :, j], fallback[:, :, j]):
                not_identical.append(j)
    return out, not_identical


def main() -> None:
    out = {}
    for key in configurations(FIRST_TWO):
        records, horizon, windows = load_records(key)
        means, scales, est = estimators(records, horizon, windows)
        ctx = test_contexts(records, horizon, windows, means, scales)
        err, not_identical = per_channel_error(ctx, est)
        gate = est["contextguard"][2]
        cg, fb = err["contextguard"], err["fallback"]
        active = [j for j in cg if gate[j] > 0]
        ratios = {j: cg[j] / fb[j] for j in active}
        names = NEW_SOURCES["configurations"].get(key, {}).get("channels")
        out[key] = {
            "windows": int(ctx.shape[0]),
            "channels": int(ctx.shape[2]),
            "active": len(active),
            "active_better_than_fallback": int(sum(v < 1 for v in ratios.values())),
            "geometric_ratio_active": geo(list(ratios.values())),
            "ratio_to_fallback": {(names[j] if names else str(j)): v for j, v in ratios.items()},
            "closed_channels_not_identical_to_fallback": not_identical,
            "relative_to_contextguard": {n: geo([err[n][j] / cg[j] for j in cg]) for n in err if n != "contextguard"},
            "per_channel_mse": err,
        }
        rel = out[key]["relative_to_contextguard"]
        print(
            f"{key:22s} C={ctx.shape[2]:2d} active better than fallback {out[key]['active_better_than_fallback']}/"
            f"{len(active)}; error relative to ContextGuard: ridge {rel['ridge']:.2f}, LW {rel['lw']:.2f}",
            flush=True,
        )
    save(out, "reconstruction.json")


if __name__ == "__main__":
    main()
