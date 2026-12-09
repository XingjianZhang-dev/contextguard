#!/usr/bin/env python3
"""Agreement of the second-revision runs with their references (Section 4.5).

gpu_vs_cpu           the Chronos-2 and TimesFM 2.5 runs on Appliances and Beijing PM2.5 were computed on CPU;
                     eight of them were repeated on the GPU used for the other second-revision runs
tirex_reference      a TiRex cell of the revision records repeated on that GPU
original_evaluator   two ContextGuard cells repeated with the evaluator of the original study, which runs HELIX

Each entry is the largest relative difference of MSE, MAE and quantile loss between a check run and its
reference. Output: ``results/summaries/second_revision/evaluator_checks.json``.
"""

from __future__ import annotations

from shared import LOSSES, REVISION, SECOND, configurations, manifests, save

KEY_OF = {path: key for key, (path, _) in configurations().items()}


def cell(a: dict) -> tuple:
    return (
        a.get("dataset_key") or KEY_OF[a["dataset_path"]],
        a["model"],
        a["severity"],
        a["corruption_seed"],
        a["repair"],
    )


def main() -> None:
    reference = {}
    for root in (SECOND / "new_sources", REVISION / "primary", REVISION / "tirex", REVISION / "heldout"):
        reference.update({cell(d["args"]): d["metrics"] for d, _ in manifests(root)})
    out = {}
    for name in ("gpu_vs_cpu", "tirex_reference", "original_evaluator"):
        diffs = [
            max(
                abs(d["metrics"][m] - reference[cell(d["args"])][m]) / abs(reference[cell(d["args"])][m])
                for m in LOSSES
            )
            for d, _ in manifests(SECOND / "evaluator_check" / name)
        ]
        out[name] = {"runs": len(diffs), "max_relative_difference": max(diffs)}
        print(f"{name:20s} {len(diffs)} runs, largest relative difference {max(diffs):.1e}")
    save(out, "evaluator_checks.json")


if __name__ == "__main__":
    main()
