#!/usr/bin/env python3
"""Second-revision analyses of the revision run records (no new runs).

populations             gated and ungated ContextGuard on each population of primary cells: 10% dropout,
                        50% dropout and all cells (Section 5.3, Supplementary Table S16)
estimators_by_dataset   gated ContextGuard against gated ridge and gated Ledoit-Wolf for every dataset, and
                        against the two classical estimators without a gate (Section 5.5, Table S18)
healthy_channels        forecasts of the channels that did not fail in a cell, ContextGuard against
                        topology, per forecaster (Section 5.11, Table S19)
by_forecaster           ContextGuard against topology for each forecaster

Output: ``results/summaries/second_revision/reanalyses.json``.
"""

from __future__ import annotations

import numpy as np
from shared import CG, LOSSES, TOPOLOGY, UNGATED, compare, effect, metrics, runs, save

SETS = ("primary", "heldout", "tirex")


def healthy_table(name: str) -> dict:
    """Cell-level losses over the windows and channels that were not dropped in that cell."""
    out = {}
    for key, r in runs(name).items():
        if key[-1] not in (CG, TOPOLOGY):
            continue
        z = r.arrays()
        keep = ~z["dropped"].astype(bool)
        out[key] = {
            loss: float(np.nanmean(np.where(keep, z[field], np.nan)))
            for loss, field in (("mse", "pc_mse"), ("mae", "pc_mae"), ("quantile_loss", "pc_ql"))
        }
        out[key].update(coverage80=r.metrics["coverage80"], width80=r.metrics["width80"])
    return out


def main() -> None:
    primary = metrics("primary")
    out = {"populations": {}, "estimators_by_dataset": {}, "healthy_channels": {}, "by_forecaster": {}}

    for label, where in (
        ("severity1", lambda c: c[2] == 1),
        ("severity3", lambda c: c[2] == 3),
        ("all", lambda c: True),
    ):
        out["populations"][label] = {
            loss: {
                "ungated_vs_topology": effect(compare(primary, UNGATED, TOPOLOGY, where), loss),
                "gated_vs_topology": effect(compare(primary, CG, TOPOLOGY, where), loss),
                "gated_vs_ungated": effect(compare(primary, CG, UNGATED, where), loss),
            }
            for loss in LOSSES
        }
    out["populations"]["gated_vs_ungated_mse_by_dataset"] = {
        ds: effect(compare(primary, CG, UNGATED, lambda c, d=ds: c[0] == d))["change"]
        for ds in sorted({k[0] for k in primary})
    }
    out["ungated_classical"] = {b: effect(compare(primary, CG, b)) for b in ("ridge_ungated", "lw_ungated")}

    for name in SETS:
        t = metrics(name)
        rows = {}
        for ds in sorted({k[0] for k in t}):
            first = next(r for k, r in runs(name).items() if k[0] == ds)
            rows[ds] = {
                "channels": len(first.gates["contextguard"]["g"]),
                "ridge_lambda": first.manifest["ridge"]["lambda"],
                "lw_shrinkage": first.manifest["lw"]["shrinkage"],
                **{
                    b: effect(compare(t, CG, b, lambda c, d=ds: c[0] == d))["change"]
                    for b in ("ridge_gated", "lw_gated")
                },
            }
        out["estimators_by_dataset"][name] = {
            "datasets": rows,
            "all": {b: effect(compare(t, CG, b)) for b in ("ridge_gated", "lw_gated")},
        }
        healthy = healthy_table(name)
        out["healthy_channels"][name] = {
            model: {
                loss: effect(compare(healthy, CG, TOPOLOGY, lambda c, m=model: c[1] == m), loss)
                for loss in ("mse", "quantile_loss")
            }
            for model in sorted({k[1] for k in healthy})
        }
        out["by_forecaster"][name] = {
            model: effect(compare(t, CG, TOPOLOGY, lambda c, m=model: c[1] == m)) for model in sorted({k[1] for k in t})
        }

    save(out, "reanalyses.json")
    for label in ("severity1", "severity3", "all"):
        p = out["populations"][label]["mse"]
        print(
            f"[{label}] MSE vs topology: ungated {p['ungated_vs_topology']['change']:+.2f}%, "
            f"gated {p['gated_vs_topology']['change']:+.2f}%; gate effect {p['gated_vs_ungated']['change']:+.2f}%"
        )


if __name__ == "__main__":
    main()
