#!/usr/bin/env python3
"""Numerical behaviour of the pairwise covariance (Section 3.2, Supplementary Table S30).

The fit-segment covariance is estimated pair by pair (natural missing values are omitted separately for each
channel pair), so it is not positive semidefinite by construction. For every configuration this script reports

  * how much natural missingness the fit segment contains and the smallest number of rows behind any pair;
  * the smallest eigenvalue of the pairwise matrix and of the stored matrix (diagonal replaced by the sample
    variances, 1e-6 I added), and the largest condition number of the regularized observed blocks
    ``Sigma_OO + lambda I`` that the repair solves (one channel missing, and the blocks of the failure
    combinations of ``failure_combinations.py``);
  * the residual of those solves, and the difference between the single-precision repair path and a
    double-precision reference on the test contexts;
  * the effect of projecting the stored matrix onto the positive semidefinite cone (eigenvalues clipped at
    zero): gate decisions, weights and test-context reconstruction error.

Output: ``results/summaries/third_revision/covariance_stability.json``.
"""

from __future__ import annotations

import numpy as np
from helpers import ALL_NAMES, RIDGE, configurations, fit_rows, save, statistics, test_rows

from contextguard.statistics import calibrate, conditional_predictor, training_segments


def pairwise(rows: list):
    """Pairwise matrix before the diagonal and 1e-6 steps, the pair counts, and the pooled mean."""
    c = rows[0].shape[1]
    msum, mcnt = np.zeros(c), np.zeros(c, dtype=np.int64)
    for r in rows:
        f = np.isfinite(r)
        msum += np.where(f, r, 0.0).sum(0)
        mcnt += f.sum(0)
    mean = msum / np.maximum(mcnt, 1)
    outer, pairs = np.zeros((c, c)), np.zeros((c, c), dtype=np.int64)
    for r in rows:
        f = np.isfinite(r)
        centred = np.where(f, r - mean, 0.0)
        outer += centred.T @ centred
        pairs += f.astype(np.int64).T @ f.astype(np.int64)
    cov = np.divide(outer, np.maximum(pairs - 1, 1), out=np.zeros_like(outer), where=pairs > 1)
    return 0.5 * (cov + cov.T), pairs, mean


def leave_one_out(cov: np.ndarray, mu: np.ndarray, rows: np.ndarray, dtype) -> np.ndarray:
    """Mean squared reconstruction error per channel with that channel missing, on complete rows."""
    c = cov.shape[0]
    rows = rows[np.isfinite(rows).all(1)].astype(dtype)
    cov_, mu_ = cov.astype(dtype), mu.astype(dtype)
    out = np.full(c, np.nan)
    for j in range(c):
        o = np.arange(c) != j
        coef = np.linalg.solve(cov_[np.ix_(o, o)] + dtype(RIDGE) * np.eye(c - 1, dtype=dtype), cov_[j, o])
        pred = mu_[j] + (rows[:, o] - mu_[o]) @ coef
        out[j] = float(np.mean((rows[:, j] - pred).astype(np.float64) ** 2))
    return out


def describe(key: str) -> dict:
    s = statistics(key)
    mu, cov, gate = s["mu"], s["cov"], s["gate"]
    c = cov.shape[0]
    fit = fit_rows(s["records"], s["means"], s["scales"], s["ends"])
    raw, pairs, _ = pairwise(fit)
    stored = raw.copy()
    diag = np.diag(stored).copy()
    np.fill_diagonal(stored, np.where(np.isfinite(diag) & (diag > 1e-6), diag, 1.0))
    stored += 1e-6 * np.eye(c)
    assert np.allclose(stored, cov, atol=1e-5, rtol=1e-5), key  # the matrix the method stores
    allfit = np.concatenate(fit, 0)
    finite = np.isfinite(allfit)
    eig_raw, eig_stored = np.linalg.eigvalsh(raw), np.linalg.eigvalsh(cov)
    conds, residuals = [], []
    for j in range(c):
        o = np.arange(c) != j
        block = cov[np.ix_(o, o)] + RIDGE * np.eye(c - 1)
        conds.append(float(np.linalg.cond(block)))
        coef = np.linalg.solve(block, cov[j, o])
        residuals.append(float(np.linalg.norm(block @ coef - cov[j, o]) / max(np.linalg.norm(cov[j, o]), 1e-300)))
    test = test_rows(s)
    e64, e32 = leave_one_out(cov, mu, test, np.float64), leave_one_out(cov, mu, test, np.float32)
    w, v = np.linalg.eigh(cov)
    psd = (v * np.maximum(w, 0.0)) @ v.T
    _, cal_rows = training_segments([r[:, :e].T for r, e in zip(s["records"], s["ends"])])
    g_psd = calibrate(cal_rows, conditional_predictor(mu, psd), mu)
    e_psd = leave_one_out(psd, mu, test, np.float64)
    active = gate > 0
    return {
        "channels": c,
        "fit_rows": int(allfit.shape[0]),
        "rows_with_missing_share": float(1 - finite.all(1).mean()),
        "missing_entry_share": float(1 - finite.mean()),
        "min_pair_rows": int(pairs.min()),
        "complete_rows": int(finite.all(1).sum()),
        "min_eigenvalue_pairwise": float(eig_raw.min()),
        "min_eigenvalue_stored": float(eig_stored.min()),
        "max_eigenvalue_stored": float(eig_stored.max()),
        "positive_definite": bool(eig_stored.min() > 0),
        "max_condition_number_leave_one_out": max(conds),
        "max_solve_residual": max(residuals),
        "single_vs_double_max_relative_difference": float(np.nanmax(np.abs(e32 - e64) / e64)),
        "psd_projection": {
            "negative_eigenvalues": int((w < 0).sum()),
            "max_abs_matrix_change": float(np.abs(psd - cov).max()),
            "decisions_identical": bool(np.array_equal(np.asarray(g_psd["g"]) > 0, active)),
            "max_abs_weight_change": float(np.abs(np.asarray(g_psd["g"]) - gate).max()),
            "max_relative_reconstruction_change": float(np.nanmax(np.abs(e_psd - e64) / e64)),
        },
    }


def main() -> None:
    out = {"configurations": {}}
    for key in configurations():
        out["configurations"][key] = d = describe(key)
        print(
            f"{ALL_NAMES.get(key, key):22s} C={d['channels']:2d} missing rows {100 * d['rows_with_missing_share']:5.1f}% "
            f"min eig pairwise {d['min_eigenvalue_pairwise']:.2e} stored {d['min_eigenvalue_stored']:.2e} "
            f"cond {d['max_condition_number_leave_one_out']:.1e} res {d['max_solve_residual']:.0e} "
            f"f32 {d['single_vs_double_max_relative_difference']:.1e} psd neg {d['psd_projection']['negative_eigenvalues']} "
            f"same {d['psd_projection']['decisions_identical']} drec {d['psd_projection']['max_relative_reconstruction_change']:.1e}",
            flush=True,
        )
    cfg = out["configurations"]
    out["summary"] = {
        "configurations": len(cfg),
        "positive_definite": sum(d["positive_definite"] for d in cfg.values()),
        "with_natural_missingness": sum(d["rows_with_missing_share"] > 0 for d in cfg.values()),
        "min_eigenvalue_stored": min(d["min_eigenvalue_stored"] for d in cfg.values()),
        "min_eigenvalue_pairwise": min(d["min_eigenvalue_pairwise"] for d in cfg.values()),
        "max_condition_number": max(d["max_condition_number_leave_one_out"] for d in cfg.values()),
        "max_solve_residual": max(d["max_solve_residual"] for d in cfg.values()),
        "single_vs_double_max_relative_difference": max(
            d["single_vs_double_max_relative_difference"] for d in cfg.values()
        ),
        "psd_decisions_identical": sum(d["psd_projection"]["decisions_identical"] for d in cfg.values()),
        "psd_max_abs_weight_change": max(d["psd_projection"]["max_abs_weight_change"] for d in cfg.values()),
        "psd_max_relative_reconstruction_change": max(
            d["psd_projection"]["max_relative_reconstruction_change"] for d in cfg.values()
        ),
    }
    print({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in out["summary"].items()})
    save(out, "covariance_stability.json")


if __name__ == "__main__":
    main()
