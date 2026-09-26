#!/usr/bin/env python3
"""Build a compact, real-data MIST example without changing the source data.

The toy set keeps three geographically adjacent airports and stratifies anchors
by the strongest Flight and Precip labels observed over 6/12/24 h. AWOS and
METAR histories are sliced to the selected anchors. GRIB records are remapped
and spatially cropped while retaining their original values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


AIRPORTS = ("ZSHC", "ZSNJ", "ZSOF")
HORIZONS = (6, 12, 24)
SPLIT_PER_AIRPORT = {"train": 64, "validation": 24, "test": 24}
HISTORY = pd.Timedelta("12h")
PATCH_HALF_WIDTH = 7


def _round_robin_stratified_sample(
    frame: pd.DataFrame, count: int, seed: int
) -> pd.DataFrame:
    """Sample across joint task signatures so rare states remain represented."""
    rng = np.random.default_rng(seed)
    queues: list[deque[int]] = []
    grouped = frame.groupby(["precip_signature", "flight_signature"], sort=True)
    for _, group in grouped:
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        queues.append(deque(int(index) for index in indices))
    rng.shuffle(queues)
    selected: list[int] = []
    while queues and len(selected) < count:
        remaining: list[deque[int]] = []
        for queue in queues:
            if queue and len(selected) < count:
                selected.append(queue.popleft())
            if queue:
                remaining.append(queue)
        queues = remaining
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} eligible anchors for requested {count}")
    return frame.loc[selected].copy()


def select_anchors(
    anchors: pd.DataFrame, targets: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    targets = targets[
        targets["horizon_hours"].isin(HORIZONS)
        & targets["target_valid"]
        & targets["flight_category_valid"]
        & targets["precip_regime_valid"]
    ].copy()
    complete = (
        targets.groupby("sample_id")["horizon_hours"].nunique().loc[lambda x: x == len(HORIZONS)].index
    )
    targets = targets[targets["sample_id"].isin(complete)].copy()
    signatures = targets.groupby("sample_id").agg(
        precip_signature=("precip_regime_id", "max"),
        flight_signature=("flight_category_id", "max"),
    )
    candidates = anchors[
        anchors["airport_code"].isin(AIRPORTS)
        & anchors["sample_id"].isin(signatures.index)
    ].join(signatures, on="sample_id")

    pieces = []
    for split_index, (split, per_airport) in enumerate(SPLIT_PER_AIRPORT.items()):
        for airport_index, airport in enumerate(AIRPORTS):
            group = candidates[
                (candidates["split"] == split)
                & (candidates["airport_code"] == airport)
            ]
            pieces.append(
                _round_robin_stratified_sample(
                    group,
                    per_airport,
                    seed + 100 * split_index + airport_index,
                )
            )
    selected = (
        pd.concat(pieces)
        .sort_values(["split", "anchor_time", "airport_code"])
        .drop(columns=["precip_signature", "flight_signature"])
        .reset_index(drop=True)
    )
    selected_targets = (
        targets[targets["sample_id"].isin(selected["sample_id"])]
        .sort_values(["split", "anchor_time", "airport_code", "horizon_hours"])
        .reset_index(drop=True)
    )
    return selected, selected_targets


def copy_metadata(source: Path, output: Path) -> None:
    metadata = output / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    airports = pd.read_parquet(source / "metadata" / "airports.parquet")
    airports[airports["airport_code"].isin(AIRPORTS)].to_parquet(
        metadata / "airports.parquet", index=False
    )
    shutil.copy2(
        source / "metadata" / "feature_schema.json",
        metadata / "feature_schema.json",
    )


def slice_station_data(
    source: Path, output: Path, anchors: pd.DataFrame, modality: str
) -> None:
    time_column = "timestamp" if modality == "awos" else "valid"
    for (year, airport), group in anchors.groupby(["year", "airport_code"]):
        source_path = (
            source
            / "Airportmist"
            / modality
            / f"year={int(year)}"
            / f"airport={airport}"
            / "data.parquet"
        )
        frame = pd.read_parquet(source_path)
        times = pd.to_datetime(frame[time_column])
        keep = np.zeros(len(frame), dtype=bool)
        for anchor_time in pd.to_datetime(group["anchor_time"]):
            start = anchor_time - HISTORY
            if modality == "awos":
                keep |= (times > start) & (times <= anchor_time)
            else:
                keep |= (times > start) & (times <= anchor_time)
        destination = (
            output
            / "Airportmist"
            / modality
            / f"year={int(year)}"
            / f"airport={airport}"
            / "data.parquet"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.loc[keep].reset_index(drop=True).to_parquet(destination, index=False)


def _matching_grib_records(source: Path, anchors: pd.DataFrame) -> pd.DataFrame:
    records = pd.read_parquet(source / "Airportmist" / "grib" / "records.parquet")
    keys = anchors[
        ["year", "grib_init_time", "grib_valid_time", "grib_lead_hours"]
    ].drop_duplicates()
    matched = records.merge(
        keys,
        left_on=["year", "init_time", "valid_time", "lead_hours"],
        right_on=["year", "grib_init_time", "grib_valid_time", "grib_lead_hours"],
        how="inner",
    )
    if len(matched) != len(keys):
        raise ValueError(
            f"Matched {len(matched)} GRIB records for {len(keys)} anchor keys"
        )
    return matched.drop(
        columns=["grib_init_time", "grib_valid_time", "grib_lead_hours"]
    ).sort_values(["year", "init_time", "valid_time", "lead_hours"])


def crop_grib(
    source: Path, output: Path, anchors: pd.DataFrame
) -> pd.DataFrame:
    matched = _matching_grib_records(source, anchors)
    airport_table = pd.read_parquet(source / "metadata" / "airports.parquet")
    airport_table = airport_table[airport_table["airport_code"].isin(AIRPORTS)]
    source_paths = matched["h5_path"].unique().tolist()
    first_path = source / source_paths[0]
    with h5py.File(first_path, "r") as first:
        latitudes = first["latitudes"][:]
        longitudes = first["longitudes"][:]
        lat_indices = [
            int(np.argmin(np.abs(latitudes - latitude)))
            for latitude in airport_table["latitude"]
        ]
        lon_indices = [
            int(np.argmin(np.abs(longitudes - longitude)))
            for longitude in airport_table["longitude"]
        ]
        lat_start = max(0, min(lat_indices) - PATCH_HALF_WIDTH)
        lat_end = min(len(latitudes), max(lat_indices) + PATCH_HALF_WIDTH + 1)
        lon_start = max(0, min(lon_indices) - PATCH_HALF_WIDTH)
        lon_end = min(len(longitudes), max(lon_indices) + PATCH_HALF_WIDTH + 1)
        feature_names = first["feature_names"][:]
        cropped_latitudes = first["latitudes"][lat_start:lat_end]
        cropped_longitudes = first["longitudes"][lon_start:lon_end]

    destination = output / "Airportmist" / "grib" / "toy_fields.h5"
    destination.parent.mkdir(parents=True, exist_ok=True)
    n = len(matched)
    f = len(feature_names)
    with h5py.File(destination, "w") as target:
        values_out = target.create_dataset(
            "values",
            shape=(n, f, len(cropped_latitudes), len(cropped_longitudes)),
            dtype="float32",
            chunks=(1, f, len(cropped_latitudes), len(cropped_longitudes)),
            compression="gzip",
            compression_opts=4,
        )
        valid_out = target.create_dataset("valid_mask", shape=(n, f), dtype="uint8")
        init_out = target.create_dataset("init_time_ns", shape=(n,), dtype="int64")
        valid_time_out = target.create_dataset("valid_time_ns", shape=(n,), dtype="int64")
        lead_out = target.create_dataset("lead_hours", shape=(n,), dtype="int16")
        target.create_dataset("feature_names", data=feature_names)
        target.create_dataset("latitudes", data=cropped_latitudes)
        target.create_dataset("longitudes", data=cropped_longitudes)

        handles: dict[str, h5py.File] = {}
        try:
            for new_id, row in enumerate(matched.itertuples(index=False)):
                if row.h5_path not in handles:
                    handles[row.h5_path] = h5py.File(source / row.h5_path, "r")
                handle = handles[row.h5_path]
                values_out[new_id] = handle[
                    "values"
                ][row.record_id, :, lat_start:lat_end, lon_start:lon_end]
                valid_out[new_id] = handle["valid_mask"][row.record_id]
                init_out[new_id] = handle["init_time_ns"][row.record_id]
                valid_time_out[new_id] = handle["valid_time_ns"][row.record_id]
                lead_out[new_id] = handle["lead_hours"][row.record_id]
        finally:
            for handle in handles.values():
                handle.close()

    output_records = matched.copy().reset_index(drop=True)
    output_records["record_id"] = np.arange(len(output_records), dtype=np.int32)
    output_records["h5_path"] = "Airportmist/grib/toy_fields.h5"
    output_records.to_parquet(
        output / "Airportmist" / "grib" / "records.parquet", index=False
    )
    return output_records


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(
    output: Path,
    anchors: pd.DataFrame,
    targets: pd.DataFrame,
    records: pd.DataFrame,
    seed: int,
) -> None:
    event_counts = {}
    for split, group in targets.groupby("split"):
        event_counts[split] = {
            "rows": int(len(group)),
            "precip": {
                str(int(key)): int(value)
                for key, value in group["precip_regime_id"].value_counts().sort_index().items()
            },
            "flight": {
                str(int(key)): int(value)
                for key, value in group["flight_category_id"].value_counts().sort_index().items()
            },
        }
    files = sorted(path for path in output.rglob("*") if path.is_file())
    manifest = {
        "name": "MIST toy dataset",
        "source": "real observations cropped from the full MIST dataset",
        "airports": list(AIRPORTS),
        "horizons_hours": list(HORIZONS),
        "history_window": str(HISTORY),
        "sampling_seed": seed,
        "anchor_counts": {
            split: int(value)
            for split, value in anchors["split"].value_counts().sort_index().items()
        },
        "target_counts": event_counts,
        "grib_records": int(len(records)),
        "files": {
            str(path.relative_to(output)).replace("\\", "/"): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Root of the complete MIST dataset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "toy",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    source = args.source_root.resolve()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)

    anchors = pd.read_parquet(source / "samples" / "anchors_base.parquet")
    targets = pd.read_parquet(
        source / "samples" / "targets_6h_12h_24h.parquet"
    )
    selected_anchors, selected_targets = select_anchors(
        anchors, targets, seed=args.seed
    )

    (output / "samples").mkdir(parents=True, exist_ok=True)
    selected_anchors.to_parquet(
        output / "samples" / "anchors_base.parquet", index=False
    )
    selected_targets.to_parquet(
        output / "samples" / "targets_6h_12h_24h.parquet", index=False
    )
    copy_metadata(source, output)
    slice_station_data(source, output, selected_anchors, "awos")
    slice_station_data(source, output, selected_anchors, "metar")
    records = crop_grib(source, output, selected_anchors)
    write_manifest(
        output, selected_anchors, selected_targets, records, seed=args.seed
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "anchors": len(selected_anchors),
                "targets": len(selected_targets),
                "grib_records": len(records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
