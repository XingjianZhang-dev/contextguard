#!/usr/bin/env python3
"""Build the four sensor networks from outside GIFT-Eval (Section 5.9) from their public archives.

    uci_appliances_10T    Appliances Energy Prediction: 27 channels at 10 minutes (the two random-noise
                          columns are exact duplicates of each other; one is kept)
    uci_beijing_pm25_H    Beijing Multi-Site Air Quality: PM2.5 at the 12 stations, hourly
    uci_beijing_pm10_H    the same network, PM10
    uci_beijing_no2_H     the same network, NO2

No other cleaning is applied: missing values stay missing, and no row or station is removed. The two
archives are downloaded from the UCI Machine Learning Repository (or read from ``--archives``), checked
against the SHA-256 values in ``experiments/configs/new_sources.json``, and each configuration is written
to ``data/new/<key>`` in the layout of the GIFT-Eval configurations (one multivariate record). The values
of every configuration are verified against the recorded content hash.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, disable_progress_bars

ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / "experiments" / "configs" / "new_sources.json").read_text())


def content_sha256(target: np.ndarray) -> str:
    """Hash of the values (little-endian float32, channels x time), independent of the storage format."""
    return hashlib.sha256(np.ascontiguousarray(target, dtype="<f4").tobytes()).hexdigest()


def directory_fingerprint(path: Path) -> str:
    """The evaluator's dataset fingerprint: file names and file hashes of the saved configuration."""
    digest = hashlib.sha256()
    for file in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(file.relative_to(path)).encode())
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def archive(name: str, folder: Path) -> bytes:
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCES['archives'][name]['url']}")
        with urllib.request.urlopen(SOURCES["archives"][name]["url"]) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCES["archives"][name]["sha256"]:
        sys.exit(f"{path}: SHA-256 {digest} differs from the recorded archive")
    return data


def appliances(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        df = pd.read_csv(z.open("energydata_complete.csv"))
    time = pd.to_datetime(df["date"])
    steps = time.diff().dropna().unique()
    assert len(steps) == 1 and steps[0] == np.timedelta64(10, "m"), steps
    kept: list[str] = []
    for column in (c for c in df.columns if c != "date"):
        if not any(np.array_equal(df[column].to_numpy(), df[k].to_numpy()) for k in kept):
            kept.append(column)
    return {"uci_appliances_10T": (df[kept].to_numpy(np.float64).T, str(time.iloc[0]), "10T", kept)}


def beijing(data: bytes):
    with zipfile.ZipFile(io.BytesIO(data)) as outer:
        inner = next(n for n in outer.namelist() if n.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(inner))) as z:
            frames = [pd.read_csv(z.open(n)) for n in sorted(z.namelist()) if n.endswith("_20130301-20170228.csv")]
    assert len(frames) == 12, len(frames)
    frames.sort(key=lambda f: f["station"].iloc[0])
    index = pd.to_datetime(frames[0][["year", "month", "day", "hour"]])
    for f in frames:
        idx = pd.to_datetime(f[["year", "month", "day", "hour"]])
        assert idx.is_monotonic_increasing and idx.diff().dropna().nunique() == 1 and idx.equals(index)
    stations = [f["station"].iloc[0] for f in frames]
    out = {}
    for key, cfg in SOURCES["configurations"].items():
        if cfg["archive"] == "beijing.zip":
            target = np.stack([f[cfg["column"]].to_numpy(np.float64) for f in frames])
            out[key] = (target, str(index.iloc[0]), "H", stations)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", type=Path, default=ROOT / "data" / "uci", help="folder with the UCI zip archives")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "new")
    args = ap.parse_args()
    disable_progress_bars()
    built = {**appliances(archive("appliances.zip", args.archives)), **beijing(archive("beijing.zip", args.archives))}
    for key, (target, start, freq, channels) in built.items():
        cfg = SOURCES["configurations"][key]
        target = target.astype(np.float32)
        assert channels == cfg["channels"] and list(target.shape) == cfg["shape"], key
        digest = content_sha256(target)
        if digest != cfg["content_sha256"]:
            sys.exit(f"{key}: values differ from the recorded configuration ({digest})")
        Dataset.from_dict({"item_id": [key], "start": [start], "freq": [freq], "target": [target]}).save_to_disk(
            str(args.output / key)
        )
        same = directory_fingerprint(args.output / key) == cfg["fingerprint"]
        print(
            f"{key}: {target.shape[0]} channels x {target.shape[1]} steps, "
            f"{100 * np.mean(~np.isfinite(target)):.2f}% missing, values verified; directory fingerprint "
            + (
                "equals the run records"
                if same
                else "differs from the run records (storage format of this datasets version)"
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
