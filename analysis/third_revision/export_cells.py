#!/usr/bin/env python3
"""Export the per-run metrics of every third-revision run to ``results/cells/third_revision.csv``."""

from __future__ import annotations

import csv

from helpers import RESULTS, THIRD, manifests

FIELDS = ("mse", "mae", "quantile_loss", "coverage80", "width80", "raw_mse")


def main() -> None:
    rows = []
    for folder in sorted({p.parent.parent for p in THIRD.glob("**/manifest.json")}):
        run_set = str(folder.relative_to(THIRD))
        for d, _ in manifests(folder):
            a = d["args"]
            rows.append(
                {
                    "set": run_set,
                    "dataset": a["dataset_key"],
                    "model": a["model"],
                    "corruption": a["corruption"],
                    "severity": a["severity"],
                    "seed": a["corruption_seed"],
                    "method": a["repair"],
                    **{k: d["metrics"][k] for k in FIELDS},
                    "windows": d["windows_evaluated"],
                    "dataset_fingerprint": d["dataset_fingerprint"],
                    "model_sha256": d["model_sha256"],
                }
            )
    rows.sort(key=lambda r: (r["set"], r["dataset"], r["model"], r["severity"], r["seed"], r["method"]))
    out = RESULTS / "cells" / "third_revision.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"results/cells/third_revision.csv  {len(rows)} runs in {len({r['set'] for r in rows})} sets")


if __name__ == "__main__":
    main()
