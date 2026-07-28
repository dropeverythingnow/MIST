#!/usr/bin/env python3
"""Validate the packaged toy data and run one AeroSiteNet forward pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT))

from scripts.data.torch_dataset import SummerMultiHorizonWeatherDataset
from scripts.models import StationGridMultiHorizonModel


def verify_data_checksums(root: Path) -> int:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for relative, metadata in manifest["files"].items():
        path = root / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["sha256"]:
            raise ValueError(f"Checksum mismatch: {relative}")
    return len(manifest["files"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=RELEASE_ROOT / "data" / "toy"
    )
    args = parser.parse_args()
    verified_files = verify_data_checksums(args.root)

    datasets = {
        split: SummerMultiHorizonWeatherDataset(
            root=args.root,
            split=split,
            target_table="targets_6h_12h_24h.parquet",
            horizons=[6, 12, 24],
            history_window="12h",
            metar_nominal_interval="30min",
            grib_patch_size=15,
            output_format="tensor",
        )
        for split in ("train", "validation", "test")
    }
    try:
        train = datasets["train"]
        sample = train[0]
        batch = next(iter(DataLoader(train, batch_size=2, shuffle=False)))
        model = StationGridMultiHorizonModel(
            awos_feature_dim=sample["awos_values"].shape[-1],
            metar_feature_dim=sample["metar_values"].shape[-1],
            grib_feature_dim=sample["grib_patch_values"].shape[0],
            grib_patch_size=sample["grib_patch_values"].shape[-1],
            airport_static_dim=sample["airport_static_features"].shape[-1],
            num_airports=train.num_airports,
            horizons=[6, 12, 24],
            type_vocab_size=train.feature_type_vocab_size,
            source_vocab_size=train.source_vocab_size,
            awos_station_indices=train.awos_station_feature_indices.tolist(),
            metar_station_indices=train.metar_station_feature_indices.tolist(),
            awos_wx_indices=train.awos_wx_feature_indices.tolist(),
            metar_wx_indices=train.metar_wx_feature_indices.tolist(),
            hidden_dim=32,
            num_heads=4,
            num_layers=1,
            dropout=0.1,
        )
        with torch.no_grad():
            output = model(
                {
                    key: value
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
            )
        checks = {
            "verified_data_files": verified_files,
            "samples": {key: len(value) for key, value in datasets.items()},
            "airports": train.airport_codes,
            "awos_shape": list(batch["awos_values"].shape),
            "metar_shape": list(batch["metar_values"].shape),
            "grib_patch_shape": list(batch["grib_patch_values"].shape),
            "flight_logits_shape": list(output["flight_logits"].shape),
            "precip_logits_shape": list(output["precip_logits"].shape),
        }
        assert checks["flight_logits_shape"] == [2, 3, 4]
        assert checks["precip_logits_shape"] == [2, 3, 3]
        print(json.dumps(checks, indent=2))
    finally:
        for dataset in datasets.values():
            dataset.close()


if __name__ == "__main__":
    main()
