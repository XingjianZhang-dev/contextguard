#!/usr/bin/env python3
"""Supplementary Fig. S7: internal-validation MSE of HELIX per epoch for the published recipe and the
extended budget, from ``results/summaries/second_revision/helix_budget.json``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shared import NAMES, PRIMARY, RESULTS, read

EXTENDED = {2021: "#4C78A8", 2022: "#72B7B2", 2023: "#9D755D"}
PUBLISHED = "#E45756"
FIRST = "Published recipe (10 epochs)"


def main() -> None:
    fits = read("helix_budget.json")["fits"]
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), constrained_layout=True)
    for ax, ds in zip(axes.flat, PRIMARY):
        for seed, color in EXTENDED.items():
            f = fits[f"extended_{ds}_seed{seed}"]
            ax.plot([p[0] for p in f["curve"]], [p[2] for p in f["curve"]], color=color, lw=0.9, alpha=0.9,
                    label=f"100 epochs, seed {seed}")  # fmt: skip
            ax.plot(f["best_epoch"], f["best_validation_mse"], "o", color=color, ms=2.5)
        f = fits[f"published_{ds}_seed2021"]
        ax.plot([p[0] for p in f["curve"]], [p[2] for p in f["curve"]], color=PUBLISHED, lw=1.6, label=FIRST)
        ax.plot(f["best_epoch"], f["best_validation_mse"], "o", color=PUBLISHED, ms=3.5)
        ax.set_title(NAMES[ds], fontsize=9)
        ax.set_xlabel("Epoch", fontsize=8)
        if ax in axes[:, 0]:
            ax.set_ylabel("Validation MSE", fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    order = [labels.index(FIRST)] + [i for i, name in enumerate(labels) if name != FIRST]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.07))  # fmt: skip
    out = RESULTS / "figures" / "figS7_helix_curves.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})  # byte-reproducible PDF
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(out.relative_to(RESULTS.parent))


if __name__ == "__main__":
    main()
