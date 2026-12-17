#!/usr/bin/env python3
"""Calibration baseline and deployed fallback (Sections 3.3 and 3.4, Supplementary Table S17).

The gate is calibrated against the fit-segment mean ``mu`` (Eq. 4). A channel that is absent over the whole
context is filled with the training-prefix location, zero in standardized units (Eq. 6), so the deployed
complete-outage repair is ``g * p`` against the fallback ``0``. On the calibration rows of every
configuration this script evaluates

  * the published calibration: weight ``a`` and improvement ``I`` of the centred prediction against ``mu``;
  * the same rule against the deployed fallback: weight ``a_deployed``, improvement ``I_deployed`` and
    gate ``g_deployed`` of the uncentred prediction against zero (the alternative calibration of Section 3.4);
  * the calibration error of the deployed repair ``g * p`` relative to the deployed fallback.

The calibration rows are rebuilt as in ``contextguard.statistics.training_segments`` and the gate is
checked against the evaluator's. Needs the data of the 14 GIFT-Eval configurations and of the two new
networks of the pre-specified test.

Output: ``results/summaries/second_revision/calibration_baseline.json``.
"""

from __future__ import annotations

import math

import numpy as np
from shared import FIRST_TWO, PRIMARY, TAU, configurations, evaluator, load_records, save

RIDGE = 1e-3


def calibration_rows(records, means, scales, ends) -> np.ndarray:
    rows = []
    for i, (target, end) in enumerate(zip(records, ends)):
        z = (target[:, :end].T.astype(np.float64) - means[i]) / scales[i]
        z = z[:: max(1, math.ceil(z.shape[0] / 10_000))]
        split = max(1, int(0.8 * z.shape[0]))
        if split < z.shape[0]:
            rows.append(z[split:])
    return np.concatenate(rows, 0)


def channels(key: str) -> list:
    records, horizon, windows = load_records(key)
    means, scales, mu, cov, gate, ends = evaluator().training_statistics(records, horizon, windows, TAU)
    mu, cov = mu.astype(np.float64), cov.astype(np.float64)
    cal = calibration_rows(records, means, scales, ends)
    n_channels = cal.shape[1]
    out = []
    for j in range(n_channels):
        others = np.arange(n_channels) != j
        valid = np.isfinite(cal[:, j]) & np.isfinite(cal[:, others]).all(1)
        if valid.sum() < max(32, 4 * n_channels):
            out.append(None)
            continue
        coef = np.linalg.solve(cov[np.ix_(others, others)] + RIDGE * np.eye(n_channels - 1), cov[j, others])
        pc = (cal[valid][:, others] - mu[others]) @ coef  # centred prediction
        yc = cal[valid, j] - mu[j]  # centred target
        y, p = cal[valid, j], mu[j] + pc  # deployed coordinates
        if pc @ pc <= 1e-12:
            out.append(None)
            continue
        a = float(np.clip(pc @ yc / (pc @ pc), 0, 1))
        improvement = (yc @ yc - np.sum((yc - a * pc) ** 2)) / max(yc @ yc, 1e-12)
        g = a if improvement >= TAU else 0.0
        a_dep = float(np.clip(p @ y / max(p @ p, 1e-12), 0, 1))
        improvement_dep = (y @ y - np.sum((y - a_dep * p) ** 2)) / max(y @ y, 1e-12)
        out.append(
            {
                "a": a,
                "I": float(improvement),
                "g": g,
                "a_deployed": a_dep,
                "I_deployed": float(improvement_dep),
                "g_deployed": a_dep if improvement_dep >= TAU else 0.0,
                "mu": float(mu[j]),
                "deployed_error_ratio": float(np.sum((y - g * p) ** 2) / (y @ y)) if g > 0 else 1.0,
                "rows": int(valid.sum()),
            }
        )
    assert np.allclose([c["g"] if c else 0 for c in out], gate, atol=1e-5), key
    return out


def describe(per_channel: list) -> dict:
    ch = [c for c in per_channel if c]
    active = [c for c in ch if c["g"] > 0]
    return {
        "channels": len(per_channel),
        "calibrated_channels": len(ch),
        "active": len(active),
        "decisions_agree": sum((c["g"] > 0) == (c["g_deployed"] > 0) for c in ch),
        "max_abs_mu": max(abs(c["mu"]) for c in ch),
        "max_abs_weight_difference": max((abs(c["a"] - c["a_deployed"]) for c in active), default=None),
        "max_deployed_error_ratio": max((c["deployed_error_ratio"] for c in active), default=None),
        "per_channel": per_channel,
    }


def main() -> None:
    out = {"configurations": {}}
    for key in configurations(FIRST_TWO):
        out["configurations"][key] = d = describe(channels(key))
        print(
            f"{key:22s} C={d['channels']:2d} active={d['active']:2d} decisions agree "
            f"{d['decisions_agree']}/{d['calibrated_channels']}",
            flush=True,
        )
    cfg = out["configurations"]
    mu_primary = [abs(c["mu"]) for k in PRIMARY for c in cfg[k]["per_channel"] if c]
    other = [k for k in cfg if k not in PRIMARY]
    out["summary"] = {
        "configurations": len(cfg),
        "channels": sum(d["channels"] for d in cfg.values()),
        "calibrated_channels": sum(d["calibrated_channels"] for d in cfg.values()),
        "decisions_agree": sum(d["decisions_agree"] for d in cfg.values()),
        "median_abs_mu_primary": float(np.median(mu_primary)),
        "max_abs_mu_primary": float(max(mu_primary)),
        "max_abs_weight_difference_primary": max(cfg[k]["max_abs_weight_difference"] or 0 for k in PRIMARY),
        "max_abs_weight_difference_other": max(cfg[k]["max_abs_weight_difference"] or 0 for k in other),
        "max_deployed_error_ratio": max(d["max_deployed_error_ratio"] or 0 for d in cfg.values()),
    }
    print(out["summary"])
    save(out, "calibration_baseline.json")


if __name__ == "__main__":
    main()
