#!/usr/bin/env python3
"""Components of the gate at forecast and reconstruction level (Section 5.3, Supplementary Tables S27 and S28).

The gate ``g_j = a_j 1[I_j >= tau]`` combines a continuous weight and a threshold. The runs of
``experiments/third_revision/evaluate_gate_variants.py`` provide, on identical cells,

    U  weight one                (``contextguard``)
    W  weight only, g = a        (``contextguard_weight``)
    T  threshold only, g = 1[I >= tau]   (``contextguard_threshold``)
    G  the gate of the method    (``contextguard_adaptive``)

This script reports

  * checks: the U, G and topology runs against the archived records of the same cells, the gate vectors against
    the archive, and runs with the forecast cache against runs without it (``cache_check``);
  * every variant against topology, and the contrasts W-U, T-U, G-W, G-T and G-U (geometric change, dataset
    cluster interval, wins and losses), pooled, by severity, by forecaster and by dataset;
  * which channels each component acts on (closed channels, channels with a weight below one);
  * the reconstruction error of each variant on the dropped coordinates of the test contexts, relative to the
    deployed fallback.

Output: ``results/summaries/third_revision/gate_variants.json``.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from helpers import (
    ALL_NAMES,
    CG,
    LOSSES,
    NEW_NAMES,
    PRIMARY,
    RECORDS,
    TAU,
    THIRD,
    TOPOLOGY,
    UNGATED,
    compare,
    effect,
    geo,
    manifests,
    save,
    table,
)

from contextguard.stats import paired_rows

WEIGHT, THRESHOLD = "contextguard_weight", "contextguard_threshold"
VARIANTS = {"U": UNGATED, "W": WEIGHT, "T": THRESHOLD, "G": CG}
CONTRASTS = (("W", "U"), ("T", "U"), ("G", "W"), ("G", "T"), ("G", "U"))
SETS = {
    "primary": (THIRD / "gate_variants" / "primary", RECORDS / "revision" / "primary", PRIMARY),
    "new_sources": (
        THIRD / "gate_variants" / "new_sources",
        RECORDS / "second_revision" / "new_sources",
        list(NEW_NAMES),
    ),
}
MODELS = ("chronos2", "timesfm25")


def relative(a: dict, b: dict) -> float:
    return max(abs(a[m] - b[m]) / abs(b[m]) for m in LOSSES)


def checks(new: dict, root, archive_root) -> dict:
    """New runs against the archive: metrics of the shared methods and the gate vectors."""
    archive = table(archive_root, where=lambda a: a["model"] in MODELS and a["repair"] in (TOPOLOGY, UNGATED, CG))
    shared = [k for k in new if k in archive]
    worst = defaultdict(float)
    for k in shared:
        worst[(k[0], k[1])] = max(worst[(k[0], k[1])], relative(new[k], archive[k]))
    gates_equal, products = {}, {}
    old = {}
    for d, _ in manifests(archive_root):
        a = d["args"]
        if a["model"] in MODELS and "gates" in d:
            old[(a["dataset_key"], a["model"])] = np.asarray(d["gates"]["contextguard"]["g"])
    for d, _ in manifests(root):
        a = d["args"]
        u = (a["dataset_key"], a["model"])
        if u in old and u not in gates_equal:
            gates_equal[u] = bool(np.allclose(np.asarray(d["gates"]["contextguard"]["g"]), old[u], atol=1e-6))
            products[u] = bool(d["gate_components"]["gate_equals_product"])
    return {
        "cells_compared": len(shared),
        "max_relative_difference": max(worst.values()) if worst else None,
        "by_dataset_model": {f"{d}|{m}": v for (d, m), v in sorted(worst.items())},
        "gate_vectors_equal_archive": sum(gates_equal.values()),
        "gate_vectors_compared": len(gates_equal),
        "gate_equals_weight_times_threshold": all(products.values()) if products else None,
        "passed": bool(worst and max(worst.values()) < 1e-4 and all(gates_equal.values())),
    }


def plain(tbl: dict, method: str, baseline: str, where) -> dict | None:
    """Geometric change, wins and losses without the bootstrap interval (used for single datasets)."""
    rows = paired_rows(tbl, method, baseline, where)
    if not rows:
        return None
    out = {}
    for m in LOSSES:
        ratio = np.asarray([r[f"log_{m}_ratio"] for r in rows])
        diff = np.asarray([r[f"{m}_difference"] for r in rows])
        out[m] = {
            "change": round((math.exp(float(ratio.mean())) - 1) * 100, 2),
            "wins": int((diff < -1e-12).sum()),
            "losses": int((diff > 1e-12).sum()),
            "ties": int((np.abs(diff) <= 1e-12).sum()),
            "n": len(rows),
        }
    return out


def contrasts(tbl: dict, where=lambda cell: True, interval: bool = True) -> dict:
    out = {"against_topology": {}, "contrasts": {}}
    have = {k[-1] for k in tbl}

    def one(method, baseline):
        if not interval:
            return plain(tbl, method, baseline, where)
        s = compare(tbl, method, baseline, where)
        return {m: effect(s, m) for m in LOSSES} if s["paired_cells"] else None

    for name, method in VARIANTS.items():
        if method in have and (e := one(method, TOPOLOGY)):
            out["against_topology"][name] = e
    for a, b in CONTRASTS:
        if VARIANTS[a] in have and VARIANTS[b] in have and (e := one(VARIANTS[a], VARIANTS[b])):
            out["contrasts"][f"{a}-{b}"] = e
    return out


def components(root) -> dict:
    """Per dataset: which channels the threshold closes and which carry a weight below one."""
    out = {}
    for d, _ in manifests(root):
        key = d["args"]["dataset_key"]
        if key in out:
            continue
        g = d["gates"]["contextguard"]
        a, improvement = np.asarray(g["a"]), np.nan_to_num(np.asarray(g["I"]), nan=-np.inf)
        active = improvement >= TAU
        out[key] = {
            "channels": int(len(a)),
            "active": int(active.sum()),
            "closed": int((~active).sum()),
            "closed_with_positive_weight": int(((~active) & (a > 0)).sum()),
            "active_weight_below_one": int((active & (a < 1 - 1e-9)).sum()),
            "active_weight_below_0.99": int((active & (a < 0.99)).sum()),
            "active_weight_below_0.9": int((active & (a < 0.9)).sum()),
            "min_active_weight": float(a[active].min()) if active.any() else None,
            "weights": a.tolist(),
            "improvements": np.asarray(g["I"]).tolist(),
        }
    return out


def reconstruction(root) -> dict:
    """Error on the dropped coordinates of the test contexts relative to the deployed fallback (Chronos-2 runs)."""
    method, fallback, gate = defaultdict(list), defaultdict(list), {}
    for d, path in manifests(root):
        a = d["args"]
        if a["model"] != "chronos2" or a["repair"] not in VARIANTS.values():
            continue
        z = np.load(path / "window_metrics.npz")
        g = d["gates"]["contextguard"]
        gate[a["dataset_key"]] = (np.asarray(g["a"]), np.nan_to_num(np.asarray(g["I"]), nan=-np.inf) >= TAU)
        for ch in range(z["dropped"].shape[1]):
            sel = z["dropped"][:, ch] & np.isfinite(z["rec_method"][:, ch])
            if sel.any():
                u = (a["dataset_key"], ch, a["repair"])
                method[u].extend(z["rec_method"][sel, ch].tolist())
                fallback[u].extend(z["rec_zero"][sel, ch].tolist())
    ratio = {u: float(np.mean(method[u]) / np.mean(fallback[u])) for u in method}
    names = {v: k for k, v in VARIANTS.items()}
    groups = {
        "all": lambda a, on: True,
        "active": lambda a, on: on,
        "closed": lambda a, on: not on,
        "active_weight_below_one": lambda a, on: on and a < 1 - 1e-9,
        "active_weight_one": lambda a, on: on and a >= 1 - 1e-9,
    }
    out = {}
    for label, keep in groups.items():
        rows = {}
        for name in VARIANTS:
            vals = [
                v
                for (ds, ch, rep), v in ratio.items()
                if names[rep] == name and keep(float(gate[ds][0][ch]), bool(gate[ds][1][ch]))
            ]
            if vals:
                rows[name] = {
                    "channels": len(vals),
                    "geometric_mean_ratio": geo(vals),
                    "better_than_fallback": sum(v < 1 for v in vals),
                    "worse_than_fallback": sum(v > 1 + 1e-9 for v in vals),
                }
        out[label] = rows
    out["per_channel"] = {f"{ds}|{ch}|{names[rep]}": v for (ds, ch, rep), v in sorted(ratio.items())}
    return out


def cache_check() -> dict | None:
    root = THIRD / "gate_variants" / "cache_check"
    if not root.is_dir():
        return None
    cached, plain = table(root), table(SETS["primary"][0])
    shared = [k for k in cached if k in plain]
    return {
        "runs_compared": len(shared),
        "datasets_models": sorted({f"{k[0]}|{k[1]}" for k in shared}),
        "max_relative_difference": max(relative(cached[k], plain[k]) for k in shared) if shared else None,
    }


def main() -> None:
    out = {"sets": {}, "cache_check": cache_check()}
    for name, (root, archive_root, keys) in SETS.items():
        if not root.is_dir():
            continue
        tbl = table(root, where=lambda a: a["model"] in MODELS and a["repair"] in (TOPOLOGY, *VARIANTS.values()))
        done = sorted({k[0] for k in tbl}, key=keys.index)
        s = {
            "datasets": done,
            "cells": len({k[:-1] for k in tbl if k[-1] == CG}),
            "checks": checks(tbl, root, archive_root),
            "pooled": contrasts(tbl),
            "by_severity": {str(sv): contrasts(tbl, lambda c, sv=sv: c[2] == sv) for sv in (1, 3)},
            "by_model": {m: contrasts(tbl, lambda c, m=m: c[1] == m, interval=False) for m in MODELS},
            "by_dataset": {d: contrasts(tbl, lambda c, d=d: c[0] == d, interval=False) for d in done},
            "components": components(root),
            "reconstruction": reconstruction(root),
        }
        out["sets"][name] = s
        print(f"[{name}] {s['cells']} cells, datasets {len(done)}; checks {s['checks']['passed']} "
              f"(max rel. diff {s['checks']['max_relative_difference']})")
        for label, e in s["pooled"]["against_topology"].items():
            m = e["mse"]
            print(f"  {label} vs topology: MSE {m['change']:+.2f} {m['ci']} W/L {m['wins']}/{m['losses']}  "
                  f"MAE {e['mae']['change']:+.2f}  QL {e['quantile_loss']['change']:+.2f}  n={m['n']}")
        for label, e in s["pooled"]["contrasts"].items():
            m = e["mse"]
            print(f"  {label}: MSE {m['change']:+.2f} {m['ci']} W/L/T {m['wins']}/{m['losses']}/{m['ties']}  "
                  f"MAE {e['mae']['change']:+.2f}  QL {e['quantile_loss']['change']:+.2f}  n={m['n']}")
    print("cache check:", out["cache_check"])
    save(out, "gate_variants.json")


if __name__ == "__main__":
    main()
