#!/usr/bin/env python3
"""Sensor networks from outside GIFT-Eval (Sections 5.9 and 5.11; Table 6, Supplementary Tables S20, S21).

From the run records of the four networks (Appliances, Beijing PM2.5, PM10 and NO2; three forecasters):

gates             training-only calibration improvement ``I`` and gate ``g`` of every channel, as recorded by
                  the evaluator before any test context is read (identical in every run of a network)
forecast          ContextGuard against topology per network and forecaster, and the sign test over the cells
                  of the two networks of the pre-specified test
estimators        gated ContextGuard against ungated ContextGuard, gated ridge and gated Ledoit-Wolf
recovery          dropout-induced MSE increase and the share recovered, with clean-input topology as reference
healthy_channels  MSE of the channels that did not fail under clean input, dropout with topology and dropout
                  with ContextGuard (windows matched by forecast start), per network, forecaster and severity

Output: ``results/summaries/second_revision/new_sources.json``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest
from shared import CG, FIRST_TWO, LOSSES, NEW_NAMES, NEW_SOURCES, SECOND, TOPOLOGY, compare, effect, manifests, save

MODELS = ("chronos2", "timesfm25", "tirex")


def main() -> None:
    metrics, folder, gates, estimators = {}, {}, {}, {}
    for d, path in manifests(SECOND / "new_sources"):
        a = d["args"]
        key = (a["dataset_key"], a["model"], a["severity"], a["corruption_seed"], a["repair"])
        metrics[key], folder[key] = d["metrics"], path
        g = d["gates"]["contextguard"]
        seen = gates.setdefault(a["dataset_key"], g)
        assert np.allclose(seen["g"], g["g"], atol=1e-6) and np.allclose(seen["I"], g["I"], atol=1e-6), path
        estimators.setdefault(a["dataset_key"], (d["ridge"]["lambda"], d["lw"]["shrinkage"]))
    clean = {
        (d["args"]["dataset_key"], d["args"]["model"], d["args"]["repair"]): (d["metrics"], path)
        for d, path in manifests(SECOND / "new_sources_clean")
    }
    out = {"gates": {}, "forecast": {}, "estimators": {}, "recovery": {}, "healthy_channels": {}}

    for src in NEW_NAMES:
        g = gates[src]
        out["gates"][src] = {
            "channels": NEW_SOURCES["configurations"][src]["channels"],
            "I": [round(v, 4) for v in g["I"]],
            "g": [round(v, 4) for v in g["g"]],
            "active": int(sum(v > 0 for v in g["g"])),
            "mean_I": round(float(np.mean(np.clip(g["I"], 0, 1))), 3),
            "ridge_lambda": estimators[src][0],
            "lw_shrinkage": estimators[src][1],
        }

    signs = []
    for src in NEW_NAMES:
        for model in MODELS:
            where = lambda c, s=src, m=model: c[0] == s and c[1] == m  # noqa: E731
            cells = [k[:4] for k in metrics if where(k) and k[4] == CG and k[:4] + (TOPOLOGY,) in metrics]
            name = f"{src}|{model}"
            s = compare(metrics, CG, TOPOLOGY, where)
            out["forecast"][name] = {loss: effect(s, loss) for loss in LOSSES}
            if src in FIRST_TWO:
                signs += [metrics[c + (CG,)]["mse"] < metrics[c + (TOPOLOGY,)]["mse"] for c in cells]
            for b in ("contextguard", "ridge_gated", "lw_gated"):
                if any(where(k) and k[4] == b for k in metrics):
                    out["estimators"][f"{name}|{b}"] = effect(compare(metrics, CG, b, where))
            top = np.mean([metrics[c + (TOPOLOGY,)]["mse"] for c in cells])
            rep = np.mean([metrics[c + (CG,)]["mse"] for c in cells])
            ref = clean[(src, model, TOPOLOGY)][0]["mse"]
            out["recovery"][name] = {
                "loss_increase_percent": round(100 * (top / ref - 1), 1),
                "recovered_percent": round(100 * (top - rep) / (top - ref), 1),
                "clean_input_identical": clean[(src, model, CG)][0] == clean[(src, model, TOPOLOGY)][0],
            }
            # healthy channels: channels that were not dropped in the window
            reference = np.load(clean[(src, model, TOPOLOGY)][1] / "window_metrics.npz")
            identical, cell_ratio = True, []
            for severity in (1, 3):
                v = {"clean": [], "topology": [], "contextguard": []}
                for seed in range(201, 206):
                    zt = np.load(folder[(src, model, severity, seed, TOPOLOGY)] / "window_metrics.npz")
                    zc = np.load(folder[(src, model, severity, seed, CG)] / "window_metrics.npz")
                    assert np.array_equal(zt["forecast_start"], reference["forecast_start"])
                    keep = ~zt["dropped"].astype(bool)
                    for label, z in (("clean", reference), ("topology", zt), ("contextguard", zc)):
                        v[label].append(float(np.nanmean(np.where(keep, z["pc_mse"], np.nan))))
                    cell_ratio.append(v["contextguard"][-1] / v["topology"][-1])
                    undisturbed = keep & ~zc["natural_any"].astype(bool)
                    diff = np.abs(zc["pc_mse"] - zt["pc_mse"])[undisturbed]
                    identical &= bool(np.all(diff[np.isfinite(diff)] <= 1e-6))
                m = {label: float(np.mean(x)) for label, x in v.items()}
                gap = m["topology"] - m["clean"]
                out["healthy_channels"][f"{name}|severity{severity}"] = {
                    **{label: round(x, 4) for label, x in m.items()},
                    "dropout_effect_percent": round(100 * (m["topology"] / m["clean"] - 1), 1),
                    "repair_vs_topology_percent": round(100 * (m["contextguard"] / m["topology"] - 1), 2),
                    "repair_vs_clean_percent": round(100 * (m["contextguard"] / m["clean"] - 1), 1),
                    "removed_fraction": round((m["topology"] - m["contextguard"]) / gap, 3)
                    if abs(gap) > 1e-9
                    else None,
                }
            out["healthy_channels"][name] = {
                "geometric_change_percent": round(100 * (math.exp(np.mean(np.log(cell_ratio))) - 1), 3),
                "identical_outside_natural_gaps": identical,
            }

    first = {k: v for k, v in out["forecast"].items() if k.split("|")[0] in FIRST_TWO}
    every = out["forecast"]
    out["summary"] = {
        "first_two": {
            "strata_with_lower_mse": sum(v["mse"]["change"] < 0 for v in first.values()),
            "strata": len(first),
            "cells": len(signs),
            "cells_won": int(sum(signs)),
            "sign_test_p": float(binomtest(sum(signs), len(signs), 0.5, alternative="greater").pvalue),
        },
        "all_four": {
            "cells": sum(v["mse"]["n"] for v in every.values()),
            "cells_won": sum(v["mse"]["wins"] for v in every.values()),
        },
    }
    save(out, "new_sources.json")
    for name, v in out["forecast"].items():
        print(f"{name:32s} MSE {v['mse']['change']:+7.2f}%  wins {v['mse']['wins']}/{v['mse']['n']}")
    print(out["summary"])


if __name__ == "__main__":
    main()
