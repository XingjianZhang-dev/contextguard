#!/usr/bin/env python3
"""Deployed error of the calibration used by ContextGuard (Section 3.4, Proposition 3, Supplementary Table S26).

The gate is calibrated with centred vectors: ``y = x - mu`` and ``p`` (Eq. 3-5, baseline ``mu``, the
fit-segment mean). A channel that is absent over the whole context is deployed as ``g * (mu + p)`` against the
fallback ``0`` (Eq. 6). For the published gate ``g`` Proposition 3 states the exact identity

    ||x||^2 - ||x - g (mu + p)||^2
        = (||y||^2 - ||y - g p||^2) + n g [ (2 - g) mu^2 + 2 mu (ybar + (1 - g) pbar) ],

where ``ybar`` and ``pbar`` are the calibration means of ``y`` and ``p``, and the first bracket equals
``I ||y||^2`` for an active channel. This script evaluates both sides on the calibration rows of every
channel of the 18 configurations, the relative reduction of the deployed fallback's error, and the size of
the second term (the only difference between the two baselines).

Output: ``results/summaries/third_revision/deployed_guarantee.json``.
"""

from __future__ import annotations

import numpy as np
from helpers import ALL_NAMES, PRIMARY, RIDGE, TAU, configurations, save, statistics


def channels(key: str) -> list:
    s = statistics(key)
    mu, cov, cal, gate = s["mu"], s["cov"], s["cal"], s["gate"]
    c = cal.shape[1]
    out = []
    for j in range(c):
        others = np.arange(c) != j
        valid = np.isfinite(cal[:, j]) & np.isfinite(cal[:, others]).all(1)
        if valid.sum() < max(32, 4 * c):
            out.append(None)
            continue
        coef = np.linalg.solve(cov[np.ix_(others, others)] + RIDGE * np.eye(c - 1), cov[j, others])
        p = (cal[valid][:, others] - mu[others]) @ coef
        y = cal[valid, j] - mu[j]
        x = cal[valid, j]
        if p @ p <= 1e-12:
            out.append(None)
            continue
        n = int(valid.sum())
        a = float(np.clip(p @ y / (p @ p), 0, 1))
        improvement = float((y @ y - np.sum((y - a * p) ** 2)) / max(y @ y, 1e-12))
        g = a if improvement >= TAU else 0.0
        assert abs(g - gate[j]) < 1e-5, (key, j, g, gate[j])
        ybar, pbar, m = float(y.mean()), float(p.mean()), float(mu[j])
        left = float(x @ x - np.sum((x - g * (m + p)) ** 2))
        centred = float(y @ y - np.sum((y - g * p) ** 2))
        shift = float(n * g * ((2 - g) * m * m + 2 * m * (ybar + (1 - g) * pbar)))
        out.append(
            {
                "g": g,
                "a": a,
                "I": improvement,
                "mu": m,
                "rows": n,
                "ybar": ybar,
                "pbar": pbar,
                "var_y": float(y @ y / n),
                "xbar": float(x.mean()),
                "left": left,
                "right": centred + shift,
                "identity_error": abs(left - (centred + shift)) / float(x @ x),  # relative to ||x||^2
                "deployed_reduction": left / float(x @ x),  # share of the deployed fallback's error removed
                "centred_share": centred / float(x @ x),
                "shift_share": shift / float(x @ x),
                # level condition: the fit-segment mean is at least as close to the calibration mean as zero is
                "level_condition": bool(abs(float(x.mean()) - m) <= abs(float(x.mean()))),
            }
        )
    return out


def describe(per_channel: list) -> dict:
    ch = [c for c in per_channel if c]
    active = [c for c in ch if c["g"] > 0]
    return {
        "channels": len(per_channel),
        "calibrated_channels": len(ch),
        "active": len(active),
        "max_identity_error": max(c["identity_error"] for c in ch),
        "min_deployed_reduction": min((c["deployed_reduction"] for c in active), default=None),
        "active_with_positive_reduction": sum(c["deployed_reduction"] > 0 for c in active),
        "active_with_reduction_at_least_tau": sum(c["deployed_reduction"] >= TAU for c in active),
        "shift_term_negative": sum(c["shift_share"] < 0 for c in active),
        "max_abs_shift_share": max((abs(c["shift_share"]) for c in active), default=None),
        "max_abs_mu": max(abs(c["mu"]) for c in ch),
        "per_channel": per_channel,
    }


def main() -> None:
    out = {"configurations": {}}
    for key in configurations():
        out["configurations"][key] = d = describe(channels(key))
        low = d["min_deployed_reduction"]
        print(
            f"{ALL_NAMES.get(key, key):22s} C={d['channels']:2d} active={d['active']:2d} positive "
            f"{d['active_with_positive_reduction']} >=tau {d['active_with_reduction_at_least_tau']} "
            f"shift<0 {d['shift_term_negative']} min reduction "
            f"{'-' if low is None else format(low, '.4f')} identity err {d['max_identity_error']:.1e}",
            flush=True,
        )
    cfg = out["configurations"]
    active = [c for d in cfg.values() for c in d["per_channel"] if c and c["g"] > 0]
    out["summary"] = {
        "configurations": len(cfg),
        "channels": sum(d["channels"] for d in cfg.values()),
        "calibrated_channels": sum(d["calibrated_channels"] for d in cfg.values()),
        "active": len(active),
        "active_with_positive_reduction": sum(c["deployed_reduction"] > 0 for c in active),
        "active_with_reduction_at_least_tau": sum(c["deployed_reduction"] >= TAU for c in active),
        "shift_term_negative": sum(c["shift_share"] < 0 for c in active),
        "min_deployed_reduction": min(c["deployed_reduction"] for c in active),
        "median_deployed_reduction": float(np.median([c["deployed_reduction"] for c in active])),
        "active_with_reduction_at_least_half": sum(c["deployed_reduction"] >= 0.5 for c in active),
        "max_deployed_error_ratio": 1 - min(c["deployed_reduction"] for c in active),
        "max_abs_shift_share": max(abs(c["shift_share"]) for c in active),
        "median_abs_shift_share": float(np.median([abs(c["shift_share"]) for c in active])),
        "max_identity_error": max(d["max_identity_error"] for d in cfg.values()),
        "primary_active": sum(1 for k in PRIMARY for c in cfg[k]["per_channel"] if c and c["g"] > 0),
    }
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in out["summary"].items()})
    save(out, "deployed_guarantee.json")


if __name__ == "__main__":
    main()
