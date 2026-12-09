#!/usr/bin/env python3
"""HELIX training budget and HELIX beyond the primary configurations (Section 5.2; Table 2, Supplementary
Tables S22 and S25, Supplementary Fig. S7).

fits            every HELIX fit of the budget study, parsed from its training log: validation curve, selected
                epoch, epochs run, training time and checkpoint hash. ``published`` is the recipe of the paper
                (10 epochs, patience 3, seed 2021) re-run with logging, ``extended`` 100 epochs with patience
                10 and seeds 2021-2023.
reproduction    whether the re-run published recipe reproduces the archived checkpoints (SHA-256) and, on the
                cells that were re-evaluated, the archived metrics
validation      best internal-validation MSE of the extended fit relative to the published fit (seed 2021,
                the seed whose validation masks are those of the published fit)
comparisons     ContextGuard against the published and against each extended HELIX on the 160 primary cells,
                each HELIX against topology, and extended against published HELIX
beyond_primary  ContextGuard against HELIX (published recipe and extended budget, seed 2021) on the held-out
                configurations whose training prefixes admit HELIX's training windows and on the four new
                sensor networks

Output: ``results/summaries/second_revision/helix_budget.json``.
"""

from __future__ import annotations

import json
import re

from shared import (
    CG,
    HELDOUT,
    LOSSES,
    NEW_NAMES,
    ORIGINAL,
    REVISION,
    SECOND,
    TOPOLOGY,
    compare,
    configurations,
    effect,
    save,
    table,
)

EPOCH = re.compile(r"Epoch (\d+) - training loss \(MAE\): ([0-9.]+), validation MSE: ([0-9.]+)")
BEST = re.compile(r"best model is from epoch#(\d+)")
KEY_OF = {path: key for key, (path, _) in configurations().items()}
by_path = lambda a: KEY_OF[a["dataset_path"]]  # noqa: E731  (the original evaluator records the path only)
TWO = lambda a: a["model"] in ("chronos2", "timesfm25")  # noqa: E731


def parse(log) -> dict | None:
    text = log.read_text(errors="ignore")
    final = [line for line in text.split("\n") if line.startswith('{"architecture"')]
    if not final:
        return None  # the fit did not produce a checkpoint
    curve = [(int(e), float(tr), float(va)) for e, tr, va in EPOCH.findall(text)]
    fit = json.loads(final[-1])
    return {
        "epochs_run": len(curve),
        "max_epochs": fit["epochs"],
        "best_epoch": int(BEST.findall(text)[-1]),
        "best_validation_mse": min(v for _, _, v in curve),
        "seconds": fit["elapsed_seconds"],
        "checkpoint_sha256": fit["artifact_sha256"],
        "curve": curve,
    }


def budget_study() -> dict:
    logs = SECOND / "helix_budget" / "training_logs"
    fits = {p.stem: parse(p) for p in sorted(logs.glob("*.log"))}
    archived = {}
    for mf in (ORIGINAL / "gift_helix_formal_test").glob("*/manifest.json"):
        d = json.loads(mf.read_text())
        archived[by_path(d["args"])] = d["imputer_sha256"]
    out = {"fits": fits, "reproduction": {}, "validation": {}, "comparisons": {}}
    out["reproduction"]["checkpoints_identical"] = {
        ds: fits[f"published_{ds}_seed2021"]["checkpoint_sha256"] == sha for ds, sha in sorted(archived.items())
    }
    rerun = table(SECOND / "helix_budget" / "published_rerun", dataset=by_path)
    published = table(ORIGINAL / "gift_helix_formal_test", dataset=by_path)
    out["reproduction"]["cells_reevaluated"] = len(rerun)
    out["reproduction"]["max_relative_metric_difference"] = max(
        abs(rerun[k][m] - published[k][m]) / abs(published[k][m]) for k in rerun for m in LOSSES
    )
    for ds in archived:
        a, b = (
            fits[f"published_{ds}_seed2021"]["best_validation_mse"],
            fits[f"extended_{ds}_seed2021"]["best_validation_mse"],
        )
        out["validation"][ds] = {"published": a, "extended": b, "ratio": b / a}
    extended = [f for name, f in fits.items() if name.startswith("extended_")]
    out["extended_fits"] = {
        "fits": len(extended),
        "stopped_before_the_epoch_limit": sum(f["epochs_run"] < f["max_epochs"] for f in extended),
        "training_hours": sum(f["seconds"] for f in extended) / 3600,
    }

    formal = ORIGINAL / "gift_sensor_v4_formal_test"
    m = table(formal, where=lambda a: a["repair"] in (CG, TOPOLOGY), dataset=by_path)
    m.update({k[:4] + ("published",): v for k, v in published.items()})
    for seed in (2021, 2022, 2023):
        runs = table(SECOND / "helix_budget" / f"extended_seed{seed}", dataset=by_path)
        m.update({k[:4] + (f"extended_seed{seed}",): v for k, v in runs.items()})
    for tag in ("published", "extended_seed2021", "extended_seed2022", "extended_seed2023"):
        s = compare(m, CG, tag)
        out["comparisons"][tag] = {loss: effect(s, loss) for loss in LOSSES}
        out["comparisons"][tag]["helix_vs_topology_mse"] = effect(compare(m, tag, TOPOLOGY))
        if tag != "published":
            out["comparisons"][tag]["extended_vs_published_mse"] = effect(compare(m, tag, "published"))
    return out


def beyond_primary() -> dict:
    m = table(REVISION / "heldout", SECOND / "new_sources", where=lambda a: a["repair"] == CG and TWO(a))
    for recipe in ("published", "extended"):
        runs = table(SECOND / "helix_beyond_primary" / recipe, dataset=by_path)
        m.update({k[:4] + (recipe,): v for k, v in runs.items()})
    trained = sorted({k[0] for k in m if k[4] == "extended"}, key=list(configurations()).index)
    out = {
        "configurations": {},
        "sets": {},
        "heldout_without_training_windows": [k for k in HELDOUT if k not in trained],
    }
    for key in trained:
        out["configurations"][key] = {
            recipe: effect(compare(m, CG, recipe, lambda c, x=key: c[0] == x)) for recipe in ("extended", "published")
        }
    for name, keys in (("heldout", [k for k in trained if k in HELDOUT]), ("new_sources", list(NEW_NAMES))):
        out["sets"][name] = {
            recipe: {loss: effect(compare(m, CG, recipe, lambda c, ks=keys: c[0] in ks), loss) for loss in LOSSES}
            for recipe in ("extended", "published")
        }
    return out


def main() -> None:
    out = {**budget_study(), "beyond_primary": beyond_primary()}
    save(out, "helix_budget.json")
    for tag, c in out["comparisons"].items():
        print(
            f"ContextGuard vs HELIX ({tag}): MSE {c['mse']['change']:+.2f}% {c['mse']['ci']}, "
            f"wins {c['mse']['wins']}/160"
        )
    for name, s in out["beyond_primary"]["sets"].items():
        e = s["extended"]["mse"]
        print(f"beyond primary, {name}: MSE {e['change']:+.2f}% {e['ci']}, wins {e['wins']}/{e['n']}")


if __name__ == "__main__":
    main()
