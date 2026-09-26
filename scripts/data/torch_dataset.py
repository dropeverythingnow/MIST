from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Literal

import h5py
import numpy as np
import pandas as pd
import json

from scripts.features.normalization import (
    RunningMoments,
    load_normalization_stats,
    save_normalization_stats,
    scalar_mean_std as _scalar_mean_std,
)
from scripts.features.schema import (
    DEFAULT_GRIB_FEATURES,
    FEATURE_TYPE_TO_ID,
    METAR_EXCLUDE_COLUMNS,
    REQUIRED_METAR_COLUMNS,
    SOURCE_TO_ID,
    TARGET_TASKS,
    infer_feature_type,
    is_awos_wx_feature,
    is_metar_wx_feature,
)

try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
except ImportError:  # pragma: no cover
    torch = None

    class TorchDataset:  # type: ignore[no-redef]
        pass

class SummerAirportWeatherDataset(TorchDataset):
    """Task adapter for the summer multimodal dataset.

    The adapter keeps modalities temporally independent:
    - AWOS is sliced on its native one-minute grid.
    - METAR is read as an irregular report sequence and padded, not resampled.
    - GRIB is read from HDF5 as the matched forecast record and sampled spatially
      at the airport point for the current w07-style vector encoder.

    Missing values are not imputed in the dataset layer. For model input they are
    normalized where finite, then missing positions are filled with zero while an
    explicit missing mask is returned.
    """

    def __init__(
        self,
        root: str | Path,
        split: str | None = "train",
        target_table: str = "targets_1h_3h.parquet",
        horizon_hours: int = 3,
        target_task: Literal["flight", "precip"] = "flight",
        history_window: str | pd.Timedelta = "6h",
        metar_nominal_interval: str | pd.Timedelta = "30min",
        metar_max_reports: int | None = None,
        awos_history: str | pd.Timedelta | None = None,
        metar_history: str | pd.Timedelta | None = None,
        grib_features: Iterable[str] | None = None,
        airport_codes: Iterable[str] | None = None,
        max_samples: int | None = None,
        normalization_stats: dict[str, object] | None = None,
        output_format: Literal["numpy", "tensor"] = "tensor",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.horizon_hours = int(horizon_hours)
        self.target_task = target_task
        self.history_window = pd.Timedelta(history_window)
        self.awos_history = self.history_window if awos_history is None else pd.Timedelta(awos_history)
        self.metar_history = self.history_window if metar_history is None else pd.Timedelta(metar_history)
        self.metar_nominal_interval = pd.Timedelta(metar_nominal_interval)
        if metar_max_reports is None:
            self.metar_max_reports = int(np.ceil(self.metar_history / self.metar_nominal_interval))
        else:
            self.metar_max_reports = int(metar_max_reports)
        self.grib_features = list(DEFAULT_GRIB_FEATURES if grib_features is None else grib_features)
        self.output_format = output_format
        if self.target_task not in TARGET_TASKS:
            raise ValueError(f"target_task must be one of {sorted(TARGET_TASKS)}")
        if self.awos_history <= pd.Timedelta(0) or self.metar_history <= pd.Timedelta(0):
            raise ValueError("awos_history and metar_history must be positive")
        if self.metar_nominal_interval <= pd.Timedelta(0):
            raise ValueError("metar_nominal_interval must be positive")
        if self.metar_max_reports <= 0:
            raise ValueError("metar_max_reports must be positive")
        if self.output_format not in {"numpy", "tensor"}:
            raise ValueError("output_format must be 'numpy' or 'tensor'")
        if self.output_format == "tensor" and torch is None:
            raise ImportError("PyTorch is required when output_format='tensor'")

        self.airports = pd.read_parquet(self.root / "metadata" / "airports.parquet")
        self.airports = self.airports.rename(columns={"Elevation(ft)": "elevation_ft"})
        self._airport_lookup = self.airports.set_index("airport_code")
        self._airport_static_stats = self._build_airport_static_stats()

        anchors = pd.read_parquet(self.root / "samples" / "anchors_base.parquet")
        targets = pd.read_parquet(self.root / "samples" / target_table)
        targets = targets[targets["horizon_hours"] == self.horizon_hours].copy()
        valid_column = "flight_category_valid" if self.target_task == "flight" else "precip_regime_valid"
        targets = targets[targets["target_valid"] & targets[valid_column]].copy()
        samples = anchors.merge(
            targets[
                [
                    "sample_id",
                    "horizon_hours",
                    "nominal_time",
                    "matched_time",
                    "flight_category_id",
                    "precip_regime_id",
                ]
            ],
            on="sample_id",
            how="inner",
        )
        if split is not None:
            samples = samples[samples["split"] == split].copy()
        if airport_codes is not None:
            allowed = {code.upper() for code in airport_codes}
            samples = samples[samples["airport_code"].isin(allowed)].copy()
        samples = samples.sort_values(["anchor_time", "airport_code"]).reset_index(drop=True)
        if max_samples is not None:
            samples = samples.iloc[: int(max_samples)].reset_index(drop=True)
        if samples.empty:
            raise ValueError("No samples matched the requested split/horizon/task filters.")
        self.samples = samples

        self._h5_cache: OrderedDict[str, h5py.File] = OrderedDict()
        self._h5_cache_maxsize = 2
        self._awos_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self._metar_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self.awos_feature_names = self._infer_awos_feature_names()
        self.metar_feature_names = self._infer_metar_feature_names()
        self._feature_schema_lookup = self._load_feature_schema()
        self.grib_records = pd.read_parquet(self.root / "Airportmist" / "grib" / "records.parquet")
        self._grib_record_lookup = {
            (
                int(row.year),
                pd.Timestamp(row.init_time).value,
                pd.Timestamp(row.valid_time).value,
                int(row.lead_hours),
            ): (int(row.record_id), str(row.h5_path))
            for row in self.grib_records.itertuples(index=False)
        }
        self.normalization_stats = self._coerce_normalization_stats(normalization_stats) if normalization_stats else None

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def awos_steps(self) -> int:
        return int(self.awos_history / pd.Timedelta(minutes=1))

    @property
    def num_target_classes(self) -> int:
        return 4 if self.target_task == "flight" else 3

    def close(self) -> None:
        while self._h5_cache:
            _, handle = self._h5_cache.popitem(last=False)
            handle.close()

    def __getstate__(self) -> dict[str, object]:
        """Drop process-local caches before pickling for DataLoader workers.

        Windows uses spawn-based multiprocessing, so Dataset objects must be
        pickled when ``num_workers > 0``. Open HDF5 handles cannot be pickled,
        and eagerly pickling cached pandas frames is also unnecessarily heavy.
        Each worker can lazily rebuild these caches from disk.
        """
        state = self.__dict__.copy()
        state["_h5_cache"] = OrderedDict()
        state["_awos_cache"] = {}
        state["_metar_cache"] = {}
        return state

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self._build_sample(self.samples.iloc[index])
        if self.output_format == "numpy":
            return sample
        return self._to_tensor(sample)

    def _build_airport_static_stats(self) -> dict[str, tuple[float, float, float]]:
        stats = {}
        for source, name in [("latitude", "latitude"), ("longitude", "longitude"), ("elevation_ft", "elevation_ft")]:
            values = pd.to_numeric(self.airports[source], errors="coerce")
            median = float(values.median()) if values.notna().any() else 0.0
            filled = values.fillna(median)
            stats[name] = (float(filled.mean()), float(max(filled.std(ddof=0), 1e-6)), median)
        return stats

    def _infer_awos_feature_names(self) -> list[str]:
        row = self.samples.iloc[0]
        frame = self._load_awos_frame(int(row["year"]), str(row["airport_code"]))
        return [column for column in frame.select_dtypes(include=["number"]).columns if column != "row_observed"]

    def _infer_metar_feature_names(self) -> list[str]:
        row = self.samples.iloc[0]
        frame = self._load_metar_frame(int(row["year"]), str(row["airport_code"]))
        numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
        return [column for column in numeric if column not in METAR_EXCLUDE_COLUMNS]

    def _load_awos_frame(self, year: int, airport_code: str) -> pd.DataFrame:
        key = (year, airport_code)
        if key not in self._awos_cache:
            path = self.root / "Airportmist" / "awos" / f"year={year}" / f"airport={airport_code}" / "data.parquet"
            frame = pd.read_parquet(path)
            frame["timestamp"] = pd.to_datetime(frame["timestamp"])
            self._awos_cache[key] = frame.sort_values("timestamp").set_index("timestamp")
        return self._awos_cache[key]

    def _load_metar_frame(self, year: int, airport_code: str) -> pd.DataFrame:
        key = (year, airport_code)
        if key not in self._metar_cache:
            path = self.root / "Airportmist" / "metar" / f"year={year}" / f"airport={airport_code}" / "data.parquet"
            frame = pd.read_parquet(path)
            missing_columns = sorted(REQUIRED_METAR_COLUMNS.difference(frame.columns))
            if missing_columns:
                raise ValueError(f"METAR parquet is missing required parsed weather columns: {missing_columns}")
            frame["valid"] = pd.to_datetime(frame["valid"])
            self._metar_cache[key] = frame.sort_values("valid").drop_duplicates("valid", keep="last").set_index("valid")
        return self._metar_cache[key]

    def _get_h5(self, h5_path: str) -> h5py.File:
        cached = self._h5_cache.get(h5_path)
        if cached is not None:
            self._h5_cache.move_to_end(h5_path)
            return cached
        handle = h5py.File(self.root / h5_path, "r")
        self._h5_cache[h5_path] = handle
        self._h5_cache.move_to_end(h5_path)
        while len(self._h5_cache) > self._h5_cache_maxsize:
            _, old = self._h5_cache.popitem(last=False)
            old.close()
        return handle

    def _airport_static_features(self, airport_code: str) -> np.ndarray:
        row = self._airport_lookup.loc[airport_code]
        lat_mean, lat_std, _ = self._airport_static_stats["latitude"]
        lon_mean, lon_std, _ = self._airport_static_stats["longitude"]
        elev_mean, elev_std, elev_median = self._airport_static_stats["elevation_ft"]
        elevation = pd.to_numeric(pd.Series([row.get("elevation_ft")]), errors="coerce").iloc[0]
        elevation_missing = float(pd.isna(elevation))
        elevation_value = elev_median if pd.isna(elevation) else float(elevation)
        return np.asarray(
            [
                (float(row["latitude"]) - lat_mean) / lat_std,
                (float(row["longitude"]) - lon_mean) / lon_std,
                (elevation_value - elev_mean) / elev_std,
                elevation_missing,
            ],
            dtype=np.float32,
        )

    def _slice_awos(self, year: int, airport_code: str, anchor_time: pd.Timestamp) -> dict[str, np.ndarray]:
        frame = self._load_awos_frame(year, airport_code)
        anchor = anchor_time.floor("1min")
        timestamps = pd.date_range(end=anchor, periods=self.awos_steps, freq="1min")
        window = frame.reindex(timestamps)
        values = window[self.awos_feature_names].to_numpy(dtype=np.float32)
        row_observed = window["row_observed"].fillna(0).to_numpy(dtype=np.float32)
        missing_mask = (~np.isfinite(values)).astype(np.float32)
        time_deltas = ((anchor - timestamps) / pd.Timedelta(minutes=1)).to_numpy(dtype=np.float32)
        return {
            "values": values,
            "missing_mask": missing_mask,
            "observed_mask": row_observed,
            "time_deltas_min": time_deltas,
        }

    def _slice_metar(self, year: int, airport_code: str, anchor_time: pd.Timestamp) -> dict[str, np.ndarray]:
        frame = self._load_metar_frame(year, airport_code)
        start = anchor_time - self.metar_history
        window = frame[(frame.index > start) & (frame.index <= anchor_time)].tail(self.metar_max_reports)
        values = np.full((self.metar_max_reports, len(self.metar_feature_names)), np.nan, dtype=np.float32)
        observed = np.zeros(self.metar_max_reports, dtype=np.float32)
        time_deltas = np.zeros(self.metar_max_reports, dtype=np.float32)
        if not window.empty:
            offset = self.metar_max_reports - len(window)
            raw = window[self.metar_feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            values[offset:, :] = raw
            observed[offset:] = 1.0
            time_deltas[offset:] = ((anchor_time - window.index) / pd.Timedelta(minutes=1)).to_numpy(dtype=np.float32)
        missing_mask = (~np.isfinite(values)).astype(np.float32)
        return {
            "values": values,
            "missing_mask": missing_mask,
            "observed_mask": observed,
            "time_deltas_min": time_deltas,
        }

    def _sample_grib(self, row: pd.Series, airport_code: str) -> dict[str, np.ndarray | np.float32]:
        key = (
            int(row["year"]),
            pd.Timestamp(row["grib_init_time"]).value,
            pd.Timestamp(row["grib_valid_time"]).value,
            int(row["grib_lead_hours"]),
        )
        if key not in self._grib_record_lookup:
            raise KeyError(f"GRIB record not found for sample {row['sample_id']}")
        record_id, h5_path = self._grib_record_lookup[key]
        handle = self._get_h5(h5_path)
        h5_features = [value.decode() if isinstance(value, bytes) else str(value) for value in handle["feature_names"][:]]
        feature_lookup = {name: index for index, name in enumerate(h5_features)}
        airport = self._airport_lookup.loc[airport_code]
        latitudes = handle["latitudes"][:]
        longitudes = handle["longitudes"][:]
        latitude_index = int(np.argmin(np.abs(latitudes - float(airport["latitude"]))))
        longitude = float(airport["longitude"])
        if np.nanmax(longitudes) > 180.0 and longitude < 0:
            longitude = longitude % 360.0
        longitude_index = int(np.argmin(np.abs(longitudes - longitude)))
        values = np.full(len(self.grib_features), np.nan, dtype=np.float32)
        valid = np.zeros(len(self.grib_features), dtype=np.float32)
        for output_index, feature in enumerate(self.grib_features):
            feature_index = feature_lookup.get(feature)
            if feature_index is None:
                continue
            if int(handle["valid_mask"][record_id, feature_index]) <= 0:
                continue
            values[output_index] = np.float32(handle["values"][record_id, feature_index, latitude_index, longitude_index])
            valid[output_index] = 1.0
        result = {
            "values": values,
            "missing_mask": (1.0 - valid).astype(np.float32),
            "valid_mask": valid,
            "lead_hours": np.float32(row["grib_lead_hours"]),
            "age_hours": np.float32((pd.Timestamp(row["anchor_time"]) - pd.Timestamp(row["grib_valid_time"])).total_seconds() / 3600.0),
        }
        patch_size = int(getattr(self, "grib_patch_size", 1))
        if patch_size > 1:
            patch_values, patch_valid = self._sample_grib_patch(
                handle=handle,
                record_id=record_id,
                feature_lookup=feature_lookup,
                latitude_index=latitude_index,
                longitude_index=longitude_index,
                patch_size=patch_size,
            )
            result["patch_values"] = patch_values
            result["patch_missing_mask"] = (1.0 - patch_valid).astype(np.float32)
            result["patch_valid_mask"] = patch_valid
        return result

    def _sample_grib_patch(
        self,
        handle: h5py.File,
        record_id: int,
        feature_lookup: dict[str, int],
        latitude_index: int,
        longitude_index: int,
        patch_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if patch_size % 2 == 0:
            raise ValueError("grib_patch_size must be odd so the airport grid point is centered.")
        half = patch_size // 2
        lat_count = int(handle["latitudes"].shape[0])
        lon_count = int(handle["longitudes"].shape[0])
        lat_start = max(0, latitude_index - half)
        lat_end = min(lat_count, latitude_index + half + 1)
        lon_start = max(0, longitude_index - half)
        lon_end = min(lon_count, longitude_index + half + 1)
        out_lat_start = half - (latitude_index - lat_start)
        out_lon_start = half - (longitude_index - lon_start)

        values = np.full((len(self.grib_features), patch_size, patch_size), np.nan, dtype=np.float32)
        valid = np.zeros((len(self.grib_features), patch_size, patch_size), dtype=np.float32)
        for output_index, feature in enumerate(self.grib_features):
            feature_index = feature_lookup.get(feature)
            if feature_index is None:
                continue
            if int(handle["valid_mask"][record_id, feature_index]) <= 0:
                continue
            patch = handle["values"][record_id, feature_index, lat_start:lat_end, lon_start:lon_end].astype(np.float32)
            out_lat_end = out_lat_start + patch.shape[0]
            out_lon_end = out_lon_start + patch.shape[1]
            values[output_index, out_lat_start:out_lat_end, out_lon_start:out_lon_end] = patch
            valid[output_index, out_lat_start:out_lat_end, out_lon_start:out_lon_end] = np.isfinite(patch).astype(np.float32)
        return values, valid

    def _normalize_values(self, key: str, values: np.ndarray) -> np.ndarray:
        if self.normalization_stats is None:
            normalized = values.astype(np.float32)
        else:
            mean = np.asarray(self.normalization_stats[f"{key}_mean"], dtype=np.float32)
            std = np.asarray(self.normalization_stats[f"{key}_std"], dtype=np.float32)
            normalized = (values.astype(np.float32) - mean) / std
        return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _normalize_grib_patch(self, values: np.ndarray) -> np.ndarray:
        if self.normalization_stats is None:
            normalized = values.astype(np.float32)
        else:
            mean = np.asarray(self.normalization_stats["grib_features_mean"], dtype=np.float32)[:, None, None]
            std = np.asarray(self.normalization_stats["grib_features_std"], dtype=np.float32)[:, None, None]
            normalized = (values.astype(np.float32) - mean) / std
        return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _normalize_scalar(self, key: str, values: np.ndarray | np.float32) -> np.ndarray | np.float32:
        if self.normalization_stats is None:
            return values.astype(np.float32) if isinstance(values, np.ndarray) else np.float32(values)
        mean = np.float32(self.normalization_stats[f"{key}_mean"])
        std = np.float32(self.normalization_stats[f"{key}_std"])
        if isinstance(values, np.ndarray):
            return ((values.astype(np.float32) - mean) / std).astype(np.float32)
        return np.float32((float(values) - float(mean)) / float(std))

    def _build_sample(self, row: pd.Series) -> dict[str, object]:
        airport_code = str(row["airport_code"])
        year = int(row["year"])
        anchor_time = pd.Timestamp(row["anchor_time"])
        awos = self._slice_awos(year, airport_code, anchor_time)
        metar = self._slice_metar(year, airport_code, anchor_time)
        grib = self._sample_grib(row, airport_code)
        target = int(row["flight_category_id"] if self.target_task == "flight" else row["precip_regime_id"])
        sample = {
            "sample_id": str(row["sample_id"]),
            "airport_code": airport_code,
            "anchor_time": anchor_time,
            "horizon_hours": np.int64(row["horizon_hours"]),
            "target": np.int64(target),
            "target_task": self.target_task,
            "airport_static_features": self._airport_static_features(airport_code),
            "awos_values": self._normalize_values("awos_values", awos["values"]),
            "awos_missing_mask": awos["missing_mask"],
            "awos_observed_mask": awos["observed_mask"],
            "awos_time_deltas_min": self._normalize_scalar("awos_time_deltas_min", awos["time_deltas_min"]),
            "metar_values": self._normalize_values("metar_values", metar["values"]),
            "metar_missing_mask": metar["missing_mask"],
            "metar_observed_mask": metar["observed_mask"],
            "metar_time_deltas_min": self._normalize_scalar("metar_time_deltas_min", metar["time_deltas_min"]),
            "grib_features": self._normalize_values("grib_features", grib["values"]),
            "grib_missing_mask": grib["missing_mask"],
            "grib_valid_mask": grib["valid_mask"],
            "grib_lead_hours": self._normalize_scalar("grib_lead_hours", grib["lead_hours"]),
            "grib_age_hours": self._normalize_scalar("grib_age_hours", grib["age_hours"]),
        }
        return sample

    def _coerce_normalization_stats(self, stats: dict[str, object]) -> dict[str, object]:
        specs = {
            "awos_values": len(self.awos_feature_names),
            "metar_values": len(self.metar_feature_names),
            "grib_features": len(self.grib_features),
        }
        output: dict[str, object] = {}
        for key, dim in specs.items():
            mean = np.asarray(stats[f"{key}_mean"], dtype=np.float32)
            std = np.asarray(stats[f"{key}_std"], dtype=np.float32)
            if mean.shape != (dim,) or std.shape != (dim,):
                raise ValueError(f"Normalization stats for {key} must have shape ({dim},)")
            output[f"{key}_mean"] = mean
            output[f"{key}_std"] = np.where(np.abs(std) < 1e-6, 1.0, std).astype(np.float32)
        for key in ["awos_time_deltas_min", "metar_time_deltas_min", "grib_lead_hours", "grib_age_hours"]:
            output[f"{key}_mean"] = np.float32(stats.get(f"{key}_mean", 0.0))
            std = np.float32(stats.get(f"{key}_std", 1.0))
            output[f"{key}_std"] = np.float32(1.0 if abs(float(std)) < 1e-6 else std)
        return output

    def fit_normalization_stats(
        self,
        sample_indices: Iterable[int] | None = None,
        max_samples: int | None = None,
    ) -> dict[str, object]:
        indices = list(range(len(self))) if sample_indices is None else [int(index) for index in sample_indices]
        if max_samples is not None:
            indices = indices[: int(max_samples)]
        if not indices:
            raise ValueError("No sample indices available for fitting normalization stats.")
        old_stats = self.normalization_stats
        self.normalization_stats = None
        awos_stats = RunningMoments(len(self.awos_feature_names))
        metar_stats = RunningMoments(len(self.metar_feature_names))
        grib_stats = RunningMoments(len(self.grib_features))
        awos_time: list[float] = []
        metar_time: list[float] = []
        grib_lead: list[float] = []
        grib_age: list[float] = []
        try:
            for index in indices:
                row = self.samples.iloc[index]
                airport_code = str(row["airport_code"])
                year = int(row["year"])
                anchor_time = pd.Timestamp(row["anchor_time"])
                awos = self._slice_awos(year, airport_code, anchor_time)
                metar = self._slice_metar(year, airport_code, anchor_time)
                grib = self._sample_grib(row, airport_code)
                awos_stats.update(awos["values"])
                metar_stats.update(metar["values"], metar["observed_mask"][:, None] > 0)
                grib_stats.update(np.asarray(grib["values"], dtype=np.float32)[None, :], np.asarray(grib["valid_mask"])[None, :] > 0)
                awos_time.extend(np.asarray(awos["time_deltas_min"], dtype=np.float32).tolist())
                metar_time.extend(np.asarray(metar["time_deltas_min"], dtype=np.float32)[metar["observed_mask"] > 0].tolist())
                grib_lead.append(float(grib["lead_hours"]))
                grib_age.append(float(grib["age_hours"]))
        finally:
            self.normalization_stats = old_stats

        awos_mean, awos_std = awos_stats.finalize()
        metar_mean, metar_std = metar_stats.finalize()
        grib_mean, grib_std = grib_stats.finalize()
        awos_time_mean, awos_time_std = _scalar_mean_std(awos_time)
        metar_time_mean, metar_time_std = _scalar_mean_std(metar_time)
        grib_lead_mean, grib_lead_std = _scalar_mean_std(grib_lead)
        grib_age_mean, grib_age_std = _scalar_mean_std(grib_age)
        stats = {
            "schema_version": "1.0.0",
            "sample_count": len(indices),
            "awos_feature_names": self.awos_feature_names,
            "metar_feature_names": self.metar_feature_names,
            "grib_feature_names": self.grib_features,
            "awos_values_mean": awos_mean,
            "awos_values_std": awos_std,
            "metar_values_mean": metar_mean,
            "metar_values_std": metar_std,
            "grib_features_mean": grib_mean,
            "grib_features_std": grib_std,
            "awos_time_deltas_min_mean": awos_time_mean,
            "awos_time_deltas_min_std": awos_time_std,
            "metar_time_deltas_min_mean": metar_time_mean,
            "metar_time_deltas_min_std": metar_time_std,
            "grib_lead_hours_mean": grib_lead_mean,
            "grib_lead_hours_std": grib_lead_std,
            "grib_age_hours_mean": grib_age_mean,
            "grib_age_hours_std": grib_age_std,
        }
        return self._coerce_normalization_stats(stats) | {
            "schema_version": "1.0.0",
            "sample_count": len(indices),
            "awos_feature_names": self.awos_feature_names,
            "metar_feature_names": self.metar_feature_names,
            "grib_feature_names": self.grib_features,
        }

    @staticmethod
    def _to_tensor(sample: dict[str, object]) -> dict[str, object]:
        tensor_sample: dict[str, object] = {}
        for key, value in sample.items():
            if key == "anchor_time":
                timestamp = pd.Timestamp(value)
                tensor_sample[key] = timestamp.isoformat()
                tensor_sample["anchor_time_ns"] = torch.tensor(timestamp.value, dtype=torch.long)
            elif key in {"sample_id", "airport_code", "target_task"}:
                tensor_sample[key] = value
            elif isinstance(value, np.ndarray):
                tensor_sample[key] = torch.from_numpy(value)
            elif isinstance(value, np.integer):
                tensor_sample[key] = torch.tensor(int(value), dtype=torch.long)
            elif isinstance(value, np.floating):
                tensor_sample[key] = torch.tensor(float(value), dtype=torch.float32)
            else:
                tensor_sample[key] = value
        return tensor_sample


class SummerMultiHorizonWeatherDataset(SummerAirportWeatherDataset):
    """Multi-horizon, multi-task adapter for 6/12/24h airport weather prediction."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = "train",
        target_table: str = "targets_6h_12h_24h.parquet",
        horizons: Iterable[int] = (6, 12, 24),
        history_window: str | pd.Timedelta = "6h",
        metar_nominal_interval: str | pd.Timedelta = "30min",
        metar_max_reports: int | None = None,
        grib_features: Iterable[str] | None = None,
        grib_patch_size: int = 1,
        airport_codes: Iterable[str] | None = None,
        max_samples: int | None = None,
        normalization_stats: dict[str, object] | None = None,
        output_format: Literal["numpy", "tensor"] = "tensor",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.horizons = [int(value) for value in horizons]
        self.history_window = pd.Timedelta(history_window)
        self.awos_history = self.history_window
        self.metar_history = self.history_window
        self.metar_nominal_interval = pd.Timedelta(metar_nominal_interval)
        self.metar_max_reports = (
            int(np.ceil(self.metar_history / self.metar_nominal_interval))
            if metar_max_reports is None
            else int(metar_max_reports)
        )
        self.grib_features = list(DEFAULT_GRIB_FEATURES if grib_features is None else grib_features)
        self.grib_patch_size = int(grib_patch_size)
        if self.grib_patch_size < 1 or self.grib_patch_size % 2 == 0:
            raise ValueError("grib_patch_size must be a positive odd integer.")
        self.output_format = output_format
        if self.output_format not in {"numpy", "tensor"}:
            raise ValueError("output_format must be 'numpy' or 'tensor'")
        if self.output_format == "tensor" and torch is None:
            raise ImportError("PyTorch is required when output_format='tensor'")

        self.airports = pd.read_parquet(self.root / "metadata" / "airports.parquet")
        self.airports = self.airports.rename(columns={"Elevation(ft)": "elevation_ft"})
        self._airport_lookup = self.airports.set_index("airport_code")
        self.airport_codes = self.airports["airport_code"].astype(str).tolist()
        self.airport_to_id = {code: index for index, code in enumerate(self.airport_codes)}
        self._airport_static_stats = self._build_airport_static_stats()

        anchors = pd.read_parquet(self.root / "samples" / "anchors_base.parquet")
        if split is not None:
            anchors = anchors[anchors["split"] == split].copy()
        if airport_codes is not None:
            allowed = {code.upper() for code in airport_codes}
            anchors = anchors[anchors["airport_code"].isin(allowed)].copy()

        targets = pd.read_parquet(self.root / "samples" / target_table)
        targets = targets[targets["horizon_hours"].isin(self.horizons)].copy()
        if split is not None and "split" in targets:
            targets = targets[targets["split"] == split].copy()

        target_sample_ids = set(targets["sample_id"].unique())
        anchors = anchors[anchors["sample_id"].isin(target_sample_ids)].copy()
        anchors = anchors.sort_values(["anchor_time", "airport_code"]).reset_index(drop=True)
        if max_samples is not None:
            anchors = anchors.iloc[: int(max_samples)].reset_index(drop=True)
        if anchors.empty:
            raise ValueError("No anchors matched the requested multi-horizon filters.")
        self.samples = anchors

        self._target_lookup = self._build_target_lookup(targets, anchors["sample_id"].tolist())

        self._h5_cache: OrderedDict[str, h5py.File] = OrderedDict()
        self._h5_cache_maxsize = 2
        self._awos_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self._metar_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self.awos_feature_names = self._infer_awos_feature_names()
        self.metar_feature_names = self._infer_metar_feature_names()
        self._feature_schema_lookup = self._load_feature_schema()
        self.grib_records = pd.read_parquet(self.root / "Airportmist" / "grib" / "records.parquet")
        self._grib_record_lookup = {
            (
                int(row.year),
                pd.Timestamp(row.init_time).value,
                pd.Timestamp(row.valid_time).value,
                int(row.lead_hours),
            ): (int(row.record_id), str(row.h5_path))
            for row in self.grib_records.itertuples(index=False)
        }
        self.normalization_stats = self._coerce_normalization_stats(normalization_stats) if normalization_stats else None

    def _build_target_lookup(self, targets: pd.DataFrame, sample_ids: list[str]) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
        horizon_to_index = {horizon: index for index, horizon in enumerate(self.horizons)}
        n = len(sample_ids)
        h = len(self.horizons)
        sample_to_index = {sample_id: index for index, sample_id in enumerate(sample_ids)}
        flight_targets = np.full((n, h), -1, dtype=np.int64)
        precip_targets = np.full((n, h), -1, dtype=np.int64)
        flight_valid = np.zeros((n, h), dtype=np.float32)
        precip_valid = np.zeros((n, h), dtype=np.float32)
        current_flight = np.full(n, -1, dtype=np.int64)
        current_precip = np.full(n, -1, dtype=np.int64)
        current_flight_valid = np.zeros(n, dtype=np.float32)
        current_precip_valid = np.zeros(n, dtype=np.float32)
        for row in targets.itertuples(index=False):
            sample_index = sample_to_index.get(row.sample_id)
            horizon_index = horizon_to_index.get(int(row.horizon_hours))
            if sample_index is None or horizon_index is None:
                continue
            flight_targets[sample_index, horizon_index] = int(row.flight_category_id)
            precip_targets[sample_index, horizon_index] = int(row.precip_regime_id)
            flight_valid[sample_index, horizon_index] = float(bool(row.flight_category_valid))
            precip_valid[sample_index, horizon_index] = float(bool(row.precip_regime_valid))
            if hasattr(row, "current_flight_category_id"):
                current_flight[sample_index] = int(row.current_flight_category_id)
                current_precip[sample_index] = int(row.current_precip_regime_id)
                current_flight_valid[sample_index] = float(bool(row.current_flight_category_valid))
                current_precip_valid[sample_index] = float(bool(row.current_precip_regime_valid))
        return {
            "flight_targets": flight_targets,
            "precip_targets": precip_targets,
            "flight_valid_mask": flight_valid,
            "precip_valid_mask": precip_valid,
            "current_flight_category_id": current_flight,
            "current_precip_regime_id": current_precip,
            "current_flight_category_valid": current_flight_valid,
            "current_precip_regime_valid": current_precip_valid,
        }

    @property
    def num_horizons(self) -> int:
        return len(self.horizons)

    @property
    def num_airports(self) -> int:
        return len(self.airport_codes)

    @property
    def awos_type_ids(self) -> np.ndarray:
        return np.asarray(self._feature_type_ids("AWOS", self.awos_feature_names), dtype=np.int64)

    @property
    def metar_type_ids(self) -> np.ndarray:
        return np.asarray(self._feature_type_ids("METAR", self.metar_feature_names), dtype=np.int64)

    @property
    def awos_wx_feature_indices(self) -> np.ndarray:
        return np.asarray(
            [index for index, name in enumerate(self.awos_feature_names) if is_awos_wx_feature(name)],
            dtype=np.int64,
        )

    @property
    def metar_wx_feature_indices(self) -> np.ndarray:
        return np.asarray(
            [index for index, name in enumerate(self.metar_feature_names) if is_metar_wx_feature(name)],
            dtype=np.int64,
        )

    @property
    def awos_station_feature_indices(self) -> np.ndarray:
        wx_indices = set(self.awos_wx_feature_indices.tolist())
        return np.asarray([index for index in range(len(self.awos_feature_names)) if index not in wx_indices], dtype=np.int64)

    @property
    def metar_station_feature_indices(self) -> np.ndarray:
        wx_indices = set(self.metar_wx_feature_indices.tolist())
        return np.asarray([index for index in range(len(self.metar_feature_names)) if index not in wx_indices], dtype=np.int64)

    @property
    def feature_type_vocab_size(self) -> int:
        return len(FEATURE_TYPE_TO_ID)

    @property
    def source_vocab_size(self) -> int:
        return len(SOURCE_TO_ID)

    def _load_feature_schema(self) -> dict[tuple[str, str], dict[str, object]]:
        path = self.root / "metadata" / "feature_schema.json"
        if not path.exists():
            return {}
        records = json.loads(path.read_text(encoding="utf-8"))
        lookup = {}
        for record in records:
            source = str(record.get("source", "")).upper()
            name = str(record.get("name", ""))
            if source and name:
                lookup[(source, name)] = record
        return lookup

    def _feature_type_ids(self, source: str, names: list[str]) -> list[int]:
        ids = []
        for name in names:
            record = self._feature_schema_lookup.get((source.upper(), name), {})
            type_name = str(record.get("type") or infer_feature_type(name))
            ids.append(FEATURE_TYPE_TO_ID.get(type_name, FEATURE_TYPE_TO_ID["continuous"]))
        return ids

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self._build_multi_sample(index)
        if self.output_format == "numpy":
            return sample
        return self._to_tensor(sample)

    def _build_multi_sample(self, index: int) -> dict[str, object]:
        row = self.samples.iloc[index]
        airport_code = str(row["airport_code"])
        year = int(row["year"])
        anchor_time = pd.Timestamp(row["anchor_time"])
        valid_times = [anchor_time + pd.Timedelta(hours=horizon) for horizon in self.horizons]
        valid_time_features = []
        for valid_time in valid_times:
            day_phase = 2.0 * np.pi * (
                (float(valid_time.dayofyear) - 1.0)
                + (float(valid_time.hour) + float(valid_time.minute) / 60.0) / 24.0
            ) / 365.25
            hour_phase = 2.0 * np.pi * (
                float(valid_time.hour) + float(valid_time.minute) / 60.0
            ) / 24.0
            valid_time_features.append(
                [np.sin(day_phase), np.cos(day_phase), np.sin(hour_phase), np.cos(hour_phase)]
            )
        awos = self._slice_awos(year, airport_code, anchor_time)
        metar = self._slice_metar(year, airport_code, anchor_time)
        grib = self._sample_grib(row, airport_code)
        airport_row = self._airport_lookup.loc[airport_code]
        grib_patch_values = grib.get("patch_values")
        grib_patch_missing_mask = grib.get("patch_missing_mask")
        grib_patch_valid_mask = grib.get("patch_valid_mask")
        if grib_patch_values is None:
            patch_shape = (len(self.grib_features), self.grib_patch_size, self.grib_patch_size)
            grib_patch_values = np.full(patch_shape, np.nan, dtype=np.float32)
            grib_patch_missing_mask = np.ones(patch_shape, dtype=np.float32)
            grib_patch_valid_mask = np.zeros(patch_shape, dtype=np.float32)
        return {
            "sample_id": str(row["sample_id"]),
            "airport_code": airport_code,
            "airport_id": np.int64(self.airport_to_id[airport_code]),
            "anchor_time": anchor_time,
            "horizon_hours": np.asarray(self.horizons, dtype=np.float32),
            "valid_time_features": np.asarray(valid_time_features, dtype=np.float32),
            "airport_static_features": self._airport_static_features(airport_code),
            "airport_latlon": np.asarray([float(airport_row["latitude"]), float(airport_row["longitude"])], dtype=np.float32),
            "awos_values": self._normalize_values("awos_values", awos["values"]),
            "awos_missing_mask": awos["missing_mask"],
            "awos_observed_mask": awos["observed_mask"],
            "awos_time_deltas_min": self._normalize_scalar("awos_time_deltas_min", awos["time_deltas_min"]),
            "awos_type_ids": self.awos_type_ids,
            "awos_source_ids": np.full(len(self.awos_feature_names), SOURCE_TO_ID["AWOS"], dtype=np.int64),
            "metar_values": self._normalize_values("metar_values", metar["values"]),
            "metar_missing_mask": metar["missing_mask"],
            "metar_observed_mask": metar["observed_mask"],
            "metar_time_deltas_min": self._normalize_scalar("metar_time_deltas_min", metar["time_deltas_min"]),
            "metar_type_ids": self.metar_type_ids,
            "metar_source_ids": np.full(len(self.metar_feature_names), SOURCE_TO_ID["METAR"], dtype=np.int64),
            "grib_features": self._normalize_values("grib_features", grib["values"]),
            "grib_missing_mask": grib["missing_mask"],
            "grib_valid_mask": grib["valid_mask"],
            "grib_patch_values": self._normalize_grib_patch(np.asarray(grib_patch_values, dtype=np.float32)),
            "grib_patch_missing_mask": np.asarray(grib_patch_missing_mask, dtype=np.float32),
            "grib_patch_valid_mask": np.asarray(grib_patch_valid_mask, dtype=np.float32),
            "grib_lead_hours": self._normalize_scalar("grib_lead_hours", grib["lead_hours"]),
            "grib_age_hours": self._normalize_scalar("grib_age_hours", grib["age_hours"]),
            "flight_targets": self._target_lookup["flight_targets"][index],
            "precip_targets": self._target_lookup["precip_targets"][index],
            "flight_valid_mask": self._target_lookup["flight_valid_mask"][index],
            "precip_valid_mask": self._target_lookup["precip_valid_mask"][index],
            "current_flight_category_id": np.int64(self._target_lookup["current_flight_category_id"][index]),
            "current_precip_regime_id": np.int64(self._target_lookup["current_precip_regime_id"][index]),
            "current_flight_category_valid": np.float32(self._target_lookup["current_flight_category_valid"][index]),
            "current_precip_regime_valid": np.float32(self._target_lookup["current_precip_regime_valid"][index]),
        }
