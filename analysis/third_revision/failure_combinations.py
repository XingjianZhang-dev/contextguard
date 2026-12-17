#!/usr/bin/env python3
"""Fixed gate under combinations of failed channels (Section 5.6, Supplementary Table S29).

The gate ``g_j`` is calibrated with channel ``j`` missing and every other channel observed. When a set ``S`` of
channels fails together, Eq. (2) is solved for the channels that remain observed, and the same ``g_j`` is applied.
For random sets of several sizes this script compares, for every failed channel ``j`` in ``S``,

  * the fixed gate ``g_j`` of the method, and
  * a pattern-specific gate ``g*_{j|S}``: Eqs. (3)-(5) recomputed on the calibration rows with the prediction
    for that set,

by the reconstruction error on the calibration rows and on the rows of the official test contexts, relative to
the deployed fallback (zero in standardized units). A second part uses the run records: the test-context
reconstruction error of gated ContextGuard in the experiments, by the number of channels that failed together.

Sizes: 1, 2, ceil(C/4), ceil(C/2), ceil(3C/4), C-1 (distinct values below C; a size that carries two of these
names is counted under 1, 2 or C-1); 20 random sets per size (``numpy.random.default_rng(20261214)``; all sets
when there are fewer).

Output: ``results/summaries/third_revision/failure_combinations.json``.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
from helpers import (
    ALL_NAMES,
    HELDOUT,
    NEW_NAMES,
    PRIMARY,
    RECORDS,
    RIDGE,
    TAU,
    configurations,
    geo,
    manifests,
    save,
    statistics,
    test_rows,
)

SETS_PER_SIZE, SEED = 20, 20261214
LABELS = ("1", "2", "C/4", "C/2", "3C/4", "C-1")


def sizes(c: int) -> dict:
    """``{size: label}`` for the distinct sizes below ``C``, in increasing order of the nominal sizes.

    When two nominal sizes coincide in a configuration, the set is counted once: under ``1``, ``2`` or ``C-1``
    if it is one of those, otherwise under the smaller fraction.
    """
    nominal = dict(zip(LABELS, (1, 2, math.ceil(c / 4), math.ceil(c / 2), math.ceil(3 * c / 4), c - 1)))
    label = {}
    for name in ("1", "2", "C-1", "C/4", "C/2", "3C/4"):
        if 1 <= nominal[name] < c:
            label.setdefault(nominal[name], name)
    out = {}
    for name in LABELS:  # iteration order fixes the random sets
        k = nominal[name]
        if 1 <= k < c and k not in out:
            out[k] = label[k]
    return out


def subsets(c: int, k: int, rng) -> list:
    if math.comb(c, k) <= SETS_PER_SIZE:
        return [tuple(s) for s in itertools.combinations(range(c), k)]
    seen = set()
    while len(seen) < SETS_PER_SIZE:
        seen.add(tuple(sorted(rng.choice(c, size=k, replace=False).tolist())))
    return sorted(seen)


def pairs(key: str) -> list:
    """One record per (failed set, failed channel)."""
    s = statistics(key)
    mu, cov, gate = s["mu"], s["cov"], s["gate"]
    c = cov.shape[0]
    cal = s["cal"][np.isfinite(s["cal"]).all(1)]
    test = test_rows(s)
    test = test[np.isfinite(test).all(1)]
    rng = np.random.default_rng(SEED)
    out = []
    for k, label in sizes(c).items():
        for failed in subsets(c, k, rng):
            obs = np.ones(c, dtype=bool)
            obs[list(failed)] = False
            block = cov[np.ix_(obs, obs)] + RIDGE * np.eye(int(obs.sum()))
            cond = float(np.linalg.cond(block))
            for j in failed:
                coef = np.linalg.solve(block, cov[j, obs])
                p_cal = (cal[:, obs] - mu[obs]) @ coef
                y_cal = cal[:, j] - mu[j]
                den = float(p_cal @ p_cal)
                a_star = float(np.clip(p_cal @ y_cal / den, 0, 1)) if den > 1e-12 else 0.0
                base = float(y_cal @ y_cal)
                i_star = (base - float(np.sum((y_cal - a_star * p_cal) ** 2))) / max(base, 1e-12)
                g_star = a_star if (i_star >= TAU and cal.shape[0] >= max(32, 4 * c)) else 0.0
                rec = {
                    "size": k,
                    "label": label,
                    "channel": int(j),
                    "g": float(gate[j]),
                    "a_star": a_star,
                    "I_star": float(i_star),
                    "g_star": g_star,
                    "condition_number": cond,
                }
                for name, rows in (("cal", cal), ("test", test)):
                    x = rows[:, j]
                    pred = mu[j] + (rows[:, obs] - mu[obs]) @ coef
                    fb = float(np.mean(x**2))
                    rec[f"{name}_fixed"] = float(np.mean((x - gate[j] * pred) ** 2)) / fb
                    rec[f"{name}_specific"] = float(np.mean((x - g_star * pred) ** 2)) / fb
                    rec[f"{name}_unit"] = float(np.mean((x - pred) ** 2)) / fb
                out.append(rec)
    return out


def aggregate(records: list) -> dict:
    """Summary of a list of pair records (active = the fixed gate is open)."""
    active = [r for r in records if r["g"] > 0]
    closed = [r for r in active if r["g_star"] == 0]
    inactive = [r for r in records if r["g"] == 0]
    if not active:
        return {"pairs": len(records), "active_pairs": 0}
    return {
        "pairs": len(records),
        "active_pairs": len(active),
        "test_fixed_beats_fallback": sum(r["test_fixed"] < 1 for r in active),
        "test_ratio_fixed": geo([r["test_fixed"] for r in active]),
        "test_ratio_specific": geo([r["test_specific"] for r in active]),
        "test_regret": geo([r["test_fixed"] / r["test_specific"] for r in active]),
        "cal_fixed_beats_fallback": sum(r["cal_fixed"] < 1 for r in active),
        "cal_ratio_fixed": geo([r["cal_fixed"] for r in active]),
        "cal_regret": geo([r["cal_fixed"] / r["cal_specific"] for r in active]),
        "max_abs_weight_difference": max(abs(r["g"] - r["a_star"]) for r in active),
        "median_abs_weight_difference": float(np.median([abs(r["g"] - r["a_star"]) for r in active])),
        "specific_gate_closed": len(closed),
        "specific_gate_closed_fixed_beats_fallback_test": sum(r["test_fixed"] < 1 for r in closed),
        "specific_gate_closed_test_ratio_fixed": geo([r["test_fixed"] for r in closed]) if closed else None,
        "inactive_pairs": len(inactive),
        "inactive_specific_gate_open": sum(r["g_star"] > 0 for r in inactive),
        "max_condition_number": max(r["condition_number"] for r in records),
    }


def by_label(records: list) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[r["label"]].append(r)
    return {label: aggregate(groups[label]) for label in LABELS if label in groups}


def experiment_patterns() -> dict:
    """Run records: gated reconstruction against the deployed fallback by the number of channels that failed together."""
    roots = {
        "primary": RECORDS / "revision" / "primary",
        "heldout": RECORDS / "revision" / "heldout",
        "new_sources": RECORDS / "second_revision" / "new_sources",
    }
    out = {}
    for name, root in roots.items():
        method, fallback, counts = defaultdict(list), defaultdict(list), defaultdict(set)
        for d, path in manifests(root):
            a = d["args"]
            if a["model"] != "chronos2" or a["repair"] != "contextguard_adaptive" or a["corruption"] == "clean":
                continue
            z = np.load(path / "window_metrics.npz")
            gate = np.asarray(d["gates"]["contextguard"]["g"])
            for ch in np.flatnonzero(gate > 0):
                sel = z["dropped"][:, ch] & np.isfinite(z["rec_method"][:, ch])
                if sel.any():
                    u = (a["dataset_key"], int(ch), int(a["severity"]))
                    method[u].extend(z["rec_method"][sel, ch].tolist())
                    fallback[u].extend(z["rec_zero"][sel, ch].tolist())
                    counts[(a["dataset_key"], int(a["severity"]))].update(z["dropped"][sel].sum(1).tolist())
        per_severity = {}
        for severity in sorted({u[2] for u in method}):
            ratio = {u: float(np.mean(method[u]) / np.mean(fallback[u])) for u in method if u[2] == severity}
            failed = sorted({int(v) for (ds, sv), vals in counts.items() if sv == severity for v in vals})
            per_severity[str(severity)] = {
                "active_channels": len(ratio),
                "better_than_fallback": sum(v < 1 for v in ratio.values()),
                "geometric_mean_ratio": geo(list(ratio.values())),
                "failed_together_min": failed[0],
                "failed_together_max": failed[-1],
                "failed_together_by_dataset": {
                    ds: sorted(int(v) for v in vals) for (ds, sv), vals in sorted(counts.items()) if sv == severity
                },
            }
        out[name] = per_severity
    return out


def main() -> None:
    out = {"configurations": {}, "sets_per_size": SETS_PER_SIZE, "seed": SEED}
    everything = {}
    for key in configurations():
        everything[key] = recs = pairs(key)
        c = statistics(key)["cov"].shape[0]
        out["configurations"][key] = {"channels": c, "by_size": by_label(recs), "all_sizes": aggregate(recs)}
        a = out["configurations"][key]["all_sizes"]
        if a["active_pairs"]:
            print(
                f"{ALL_NAMES.get(key, key):22s} C={c:2d} active pairs {a['active_pairs']:4d} test: fixed beats fallback "
                f"{a['test_fixed_beats_fallback']:4d} ratio {a['test_ratio_fixed']:.3f} regret {a['test_regret']:.3f} "
                f"specific gate closed {a['specific_gate_closed']}",
                flush=True,
            )
    groups = {"primary": PRIMARY, "heldout": HELDOUT, "new_sources": list(NEW_NAMES), "all": list(everything)}
    out["pooled"] = {}
    for name, keys in groups.items():
        multi = [r for k in keys for r in everything[k] if out["configurations"][k]["channels"] > 2]
        out["pooled"][name] = {"by_size": by_label(multi), "sizes_above_one": aggregate([r for r in multi if r["size"] > 1])}
    out["two_channel_configurations"] = [k for k in everything if out["configurations"][k]["channels"] == 2]
    out["experiment_patterns"] = experiment_patterns()
    for name in ("primary", "heldout", "new_sources", "all"):
        for label, a in out["pooled"][name]["by_size"].items():
            if a["active_pairs"]:
                print(
                    f"[{name:11s}] |S|={label:4s} active {a['active_pairs']:4d} beats fallback (test) "
                    f"{a['test_fixed_beats_fallback']:4d} ratio {a['test_ratio_fixed']:.3f} specific "
                    f"{a['test_ratio_specific']:.3f} regret {a['test_regret']:.3f} closed {a['specific_gate_closed']}"
                )
    for name, per in out["experiment_patterns"].items():
        for severity, a in per.items():
            print(
                f"[{name}] severity {severity}: {a['better_than_fallback']}/{a['active_channels']} active channels "
                f"better than the fallback, ratio {a['geometric_mean_ratio']:.3f}, "
                f"{a['failed_together_min']}-{a['failed_together_max']} channels failed together"
            )
    save(out, "failure_combinations.json")


if __name__ == "__main__":
    main()
