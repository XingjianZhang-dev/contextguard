#!/usr/bin/env python3
"""HELIX jobs of the second revision: training budget on the primary configurations, and HELIX on the
held-out configurations and the new sensor networks.

    helix_jobs.py train {budget|beyond}     print one training command per fit (name|arguments)
    helix_jobs.py eval {budget|beyond} [N]  evaluate every trained checkpoint, N runs in parallel (resumable)
    helix_jobs.py check                     two ContextGuard cells with the evaluator of the original study

budget   the recipe of the paper (``experiments/original/configs/helix_imputer_train.json``: 10 epochs,
         patience 3, seed 2021) re-run with logging, and the extended budget (100 epochs, patience 10,
         seeds 2021-2023); only epochs, patience, seed and output differ. Every archived HELIX run
         (``records/original/gift_helix_formal_test``) is then repeated with each extended checkpoint and
         otherwise identical arguments, read from its manifest.
beyond   both recipes with seed 2021 on the six held-out configurations and the four new networks, evaluated
         with Chronos-2 and TimesFM 2.5 on both severities and five fault seeds. Configurations whose
         training prefix admits no leakage-free training window produce no checkpoint and are skipped.

Training and evaluation use the programs of the original study (``train_helix_imputer.py``,
``run_gift_fault_eval.py``). ``run_helix.sh`` runs the complete sequence.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs" / "second_revision"
ARCHIVED = ROOT / "records" / "original" / "gift_helix_formal_test"
EVALUATOR = "experiments/original/scripts/run_gift_fault_eval.py"
CONFIG = json.loads((ROOT / "experiments/original/configs/helix_imputer_train.json").read_text())
SHARED = CONFIG["shared"]
RECIPES = {"published": (SHARED["epochs"], SHARED["patience"]), "extended": (100, 10)}
MODELS = {"chronos2": "models/amazon-chronos-2", "timesfm25": "models/google-timesfm-2.5-200m-pytorch"}
FIXED = (
    f"--context-length {SHARED['context_length']} --max-train-windows {SHARED['max_train_windows']} "
    f"--max-val-windows {SHARED['max_val_windows']} --batch-size {SHARED['batch_size']} "
    f"--d-model {SHARED['d_model']} --n-heads {SHARED['n_heads']} --n-layers {SHARED['n_layers']}"
)
BEYOND = {}
for line in (ROOT / "experiments/configs/heldout.tsv").read_text().split("\n"):
    if line.strip():
        key, path, horizon = line.split("\t")
        BEYOND[key] = (f"data/GiftEval/{path}", int(horizon))
for key in ("uci_appliances_10T", "uci_beijing_pm25_H", "uci_beijing_pm10_H", "uci_beijing_no2_H"):
    BEYOND[key] = (f"data/new/{key}", 48)


def train_list(study: str) -> None:
    if study == "budget":
        for ds, d in CONFIG["datasets"].items():
            base = f"--dataset-path {d['path']} --prediction-length {d['prediction_length']} {FIXED}"
            epochs, patience = RECIPES["published"]
            print(
                f"published_{ds}_seed2021|{base} --epochs {epochs} --patience {patience} --seed {SHARED['seed']} "
                f"--output artifacts/helix_budget/published/{ds}_seed2021"
            )
            for seed in (2021, 2022, 2023):
                print(
                    f"extended_{ds}_seed{seed}|{base} --epochs 100 --patience 10 --seed {seed} "
                    f"--output artifacts/helix_budget/extended/{ds}_seed{seed}"
                )
    else:
        for recipe, (epochs, patience) in RECIPES.items():
            for key, (path, horizon) in BEYOND.items():
                print(
                    f"{recipe}_{key}_seed2021|--dataset-path {path} --prediction-length {horizon} {FIXED} --seed 2021 "
                    f"--epochs {epochs} --patience {patience} "
                    f"--output artifacts/helix_beyond_primary/{recipe}/{key}_seed2021"
                )


def command(args: dict, out: Path, imputer: str | None) -> list[str]:
    cmd = [sys.executable, EVALUATOR]
    for k, v in args.items():
        if k not in ("output", "imputer_path"):
            cmd += [f"--{k.replace('_', '-')}", str(v)]
    if imputer:
        cmd += ["--imputer-path", imputer]
    return cmd + ["--output", str(out.relative_to(ROOT))]


def budget_jobs() -> list:
    jobs = []
    for mf in sorted(ARCHIVED.glob("*/manifest.json")):
        args = json.loads(mf.read_text())["args"]
        ds = Path(args["imputer_path"]).name.rsplit("_seed", 1)[0]
        targets = [
            (f"extended_seed{seed}", f"artifacts/helix_budget/extended/{ds}_seed{seed}") for seed in (2021, 2022, 2023)
        ]
        if mf.parent.name.startswith("bitbrains_fast_5T_chronos2_sensor_dropout_1_"):
            # the re-run published checkpoint is evaluated on five archived cells
            targets.append(("published_rerun", f"artifacts/helix_budget/published/{ds}_seed2021"))
        for tag, imputer in targets:
            out = OUT / "helix_budget" / tag / mf.parent.name
            if (ROOT / imputer / "manifest.json").exists() and not (out / "manifest.json").exists():
                jobs.append((command(args, out, imputer), out))
    return jobs


def cell(key: str, model: str, severity: int, seed: int, repair: str, out: Path, imputer: str | None) -> tuple:
    template = json.loads(next(ARCHIVED.glob("*_chronos2_*/manifest.json")).read_text())["args"]
    path, horizon = BEYOND[key]
    template.update(
        dataset_path=path, prediction_length=horizon, model=model, model_path=MODELS[model],
        severity=severity, corruption_seed=seed, repair=repair,
    )  # fmt: skip
    return command(template, out, imputer), out


def beyond_jobs() -> list:
    jobs = []
    for recipe in RECIPES:
        for key in BEYOND:
            imputer = f"artifacts/helix_beyond_primary/{recipe}/{key}_seed2021"
            if not (ROOT / imputer / "manifest.json").exists():
                continue
            for model in MODELS:
                for severity in (1, 3):
                    for seed in range(201, 206):
                        out = (
                            OUT
                            / "helix_beyond_primary"
                            / recipe
                            / f"{key}_{model}_sensor_dropout_{severity}_helix_{seed}"
                        )
                        if not (out / "manifest.json").exists():
                            jobs.append(cell(key, model, severity, seed, "helix", out, imputer))
    return jobs


def check_jobs() -> list:
    folder = OUT / "evaluator_check" / "original_evaluator"
    return [
        cell(
            key,
            "chronos2",
            1,
            201,
            "contextguard_adaptive",
            folder / f"{key}_chronos2_1_contextguard_adaptive_201",
            None,
        )
        for key in ("ett1_H", "uci_beijing_pm25_H")
    ]


def run(job) -> int:
    cmd, out = job
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        (out.parent / f"FAILED_{out.name}.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
    return r.returncode


def main() -> int:
    step = sys.argv[1]
    if step == "train":
        train_list(sys.argv[2])
        return 0
    if step == "check":
        jobs, workers = check_jobs(), 2
    else:
        jobs = budget_jobs() if sys.argv[2] == "budget" else beyond_jobs()
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    print(f"{step}: {len(jobs)} runs", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(run, jobs))
    print(f"{step}: done, {sum(c != 0 for c in codes)} failed", flush=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
