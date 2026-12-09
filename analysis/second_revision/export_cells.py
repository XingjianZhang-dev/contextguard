#!/usr/bin/env python3
"""Export the per-run metrics of every second-revision run to ``results/cells/second_revision.csv``."""

from __future__ import annotations

import csv

from shared import RESULTS, SECOND, configurations, manifests

FIELDS = ("mse", "mae", "quantile_loss", "coverage80", "width80", "raw_mse")
KEY_OF = {path: key for key, (path, _) in configurations().items()}


def main() -> None:
    rows = []
    for path in sorted(p.parent for p in SECOND.glob("**/manifest.json")):
        run_set = str(path.parent.relative_to(SECOND))
        if any(r["set"] == run_set for r in rows):
            continue
        for d, _ in manifests(path.parent):
            a = d["args"]
            rows.append(
                {
                    "set": run_set,
                    "dataset": a.get("dataset_key") or KEY_OF[a["dataset_path"]],
                    "model": a["model"],
                    "corruption": a["corruption"],
                    "severity": a["severity"],
                    "seed": a["corruption_seed"],
                    "method": a["repair"],
                    **{k: d["metrics"][k] for k in FIELDS},
                    "windows": d["windows_evaluated"],
                    "dataset_fingerprint": d["dataset_fingerprint"],
                    "model_sha256": d["model_sha256"],
                    "imputer_sha256": d.get("imputer_sha256", ""),
                }
            )
    rows.sort(key=lambda r: (r["set"], r["dataset"], r["model"], r["severity"], r["seed"], r["method"]))
    out = RESULTS / "cells" / "second_revision.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"results/cells/second_revision.csv  {len(rows)} runs in {len({r['set'] for r in rows})} sets")


if __name__ == "__main__":
    main()
