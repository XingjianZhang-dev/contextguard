"""Paths, names and loaders shared by the second-revision analyses."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from common import (  # noqa: E402,F401
    FORECASTERS,
    NAMES,
    RECORDS,
    RESULTS,
    compare,
    metrics,
    read_json,
    runs,
    write_json,
)

SECOND = RECORDS / "second_revision"
REVISION = RECORDS / "revision"
ORIGINAL = RECORDS / "original"
SUMMARIES = RESULTS / "summaries" / "second_revision"
NEW_DATA = ROOT / "data" / "new"
NEW_SOURCES = json.loads((ROOT / "experiments" / "configs" / "new_sources.json").read_text())
NEW_NAMES = {
    "uci_appliances_10T": "Appliances",
    "uci_beijing_pm25_H": "Beijing PM2.5",
    "uci_beijing_pm10_H": "Beijing PM10",
    "uci_beijing_no2_H": "Beijing NO$_2$",
}
FIRST_TWO = ("uci_appliances_10T", "uci_beijing_pm25_H")  # the two networks of the pre-specified test (Section 4.3)
PRIMARY = list(NAMES)[:8]
HELDOUT = list(NAMES)[8:]
CG, UNGATED, TOPOLOGY = "contextguard_adaptive", "contextguard", "topology"
LOSSES = ("mse", "mae", "quantile_loss")
TAU, CONTEXT, MAX_WINDOWS = 0.05, 512, 256


def read(name: str) -> dict:
    return json.loads((SUMMARIES / name).read_text())


def save(obj, name: str) -> None:
    write_json(obj, SUMMARIES / name)
    print(f"wrote results/summaries/second_revision/{name}")


def geo(values) -> float:
    values = [v for v in values if np.isfinite(v) and v > 0]
    return float(math.exp(np.mean(np.log(values)))) if values else float("nan")


def effect(summary: dict, loss: str = "mse") -> dict:
    m = summary["metrics"][loss]
    return {
        "change": round(m["geometric_relative_change_percent"], 2),
        "ci": [round(v, 2) for v in m["dataset_cluster_bootstrap_ci95_percent"]],
        "wins": m["wins"],
        "losses": m["losses"],
        "ties": m["ties"],
        "n": summary["paired_cells"],
    }


def manifests(root: Path, pattern: str = "*/manifest.json"):
    """``(manifest, run directory)`` of every run below ``root``."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found; run scripts/fetch_records.sh first")
    for path in sorted(root.glob(pattern)):
        yield json.loads(path.read_text()), path.parent


def table(*roots: Path, method=None, where=lambda a: True, dataset=lambda a: a["dataset_key"]) -> dict:
    """``{(dataset, model, severity, seed, method): metrics}`` of the runs below ``roots``."""
    out = {}
    for root in roots:
        for d, _ in manifests(root):
            a = d["args"]
            if where(a):
                out[(dataset(a), a["model"], a["severity"], a["corruption_seed"], method or a["repair"])] = d["metrics"]
    return out


def gift_configs() -> dict:
    out = {}
    for tsv in ("primary.tsv", "heldout.tsv"):
        for line in (ROOT / "experiments" / "configs" / tsv).read_text().split("\n"):
            if line.strip():
                key, path, horizon = line.split("\t")
                out[key] = (f"data/GiftEval/{path}", int(horizon))
    return out


def configurations(new=tuple(NEW_NAMES)) -> dict:
    """``{key: (dataset path relative to the repository, horizon)}``: GIFT-Eval configurations, then new networks."""
    return {**gift_configs(), **{k: (f"data/new/{k}", NEW_SOURCES["configurations"][k]["horizon"]) for k in new}}


def evaluator():
    """The original evaluator module (data handling and training statistics); needs PyTorch to be installed."""
    sys.path.insert(0, str(ROOT / "experiments" / "original" / "scripts"))
    import run_gift_fault_eval as base

    return base


def load_records(key: str):
    """Records ``(channels, time)``, horizon and number of test windows of one configuration."""
    from datasets import load_from_disk

    base = evaluator()
    path, horizon = configurations()[key]
    if not (ROOT / path).is_dir():
        raise FileNotFoundError(f"{path} not found; see experiments/second_revision/README.md")
    ds = load_from_disk(str(ROOT / path)).with_format("numpy")
    records = [base.as_target(ds[i]) for i in range(len(ds))]
    if key in NEW_SOURCES["configurations"]:
        digest = hashlib.sha256(np.ascontiguousarray(records[0], dtype="<f4").tobytes()).hexdigest()
        assert digest == NEW_SOURCES["configurations"][key]["content_sha256"], key
    return records, horizon, base.split_windows(min(r.shape[1] for r in records), horizon)


def test_contexts(records, horizon, windows, means, scales) -> np.ndarray:
    """Standardized contexts of the official test windows, ``(windows, time, channels)``."""
    desc = evaluator().descriptors_for_split(records, horizon, windows, CONTEXT, "test", MAX_WINDOWS)
    return np.asarray([(records[ri][:, fs - CONTEXT : fs].T - means[ri]) / scales[ri] for ri, fs in desc], np.float32)
