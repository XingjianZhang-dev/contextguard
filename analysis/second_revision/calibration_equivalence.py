#!/usr/bin/env python3
"""Forecast-level equivalence of the two calibration baselines (Section 3.4, Supplementary Table S23).

Every ContextGuard cell of the study is repeated with the gate calibrated against the deployed fallback
(the alternative calibration of Section 3.4; record name ``contextguard_depcal``) and compared with the published gate: geometric
change over the cells of each evaluation set, the change of every configuration, and whether the two
gates make the same activation decisions.

Output: ``results/summaries/second_revision/calibration_equivalence.json``.
"""

from __future__ import annotations

from shared import CG, LOSSES, REVISION, SECOND, compare, manifests, save, table

SETS = {
    "primary": [REVISION / "primary"],
    "tirex": [REVISION / "tirex"],
    "heldout": [REVISION / "heldout"],
    "new_sources": [SECOND / "new_sources"],
}


def main() -> None:
    out, identical = {"sets": {}}, []
    for name, published in SETS.items():
        m = table(*published, where=lambda a: a["repair"] == CG, method="published")
        m.update(table(SECOND / "calibration_baseline" / name, method="deployed"))
        identical += [d["depcal_decisions_identical"] for d, _ in manifests(SECOND / "calibration_baseline" / name)]
        s = compare(m, "deployed", "published")
        change = lambda x, loss="mse": round(x["metrics"][loss]["geometric_relative_change_percent"], 3)  # noqa: E731
        out["sets"][name] = {
            "cells": s["paired_cells"],
            **{loss: change(s, loss) for loss in LOSSES},
            "mse_by_configuration": {
                ds: change(compare(m, "deployed", "published", lambda c, x=ds: c[0] == x))
                for ds in sorted({k[0] for k in m if k[4] == "deployed"})
            },
        }
    out["runs"] = len(identical)
    out["activation_decisions_identical_in_all_runs"] = all(identical)
    out["max_abs_set_mse_change"] = max(abs(v["mse"]) for v in out["sets"].values())
    out["max_abs_configuration_mse_change"] = max(
        abs(x) for v in out["sets"].values() for x in v["mse_by_configuration"].values()
    )
    save(out, "calibration_equivalence.json")
    for name, v in out["sets"].items():
        print(
            f"{name:12s} {v['cells']:3d} cells  MSE {v['mse']:+.2f}%  MAE {v['mae']:+.2f}%  "
            f"QL {v['quantile_loss']:+.2f}%"
        )
    print(f"decisions identical in all {out['runs']} runs: {out['activation_decisions_identical_in_all_runs']}")


if __name__ == "__main__":
    main()
