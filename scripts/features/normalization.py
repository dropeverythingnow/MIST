from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class RunningMoments:
    def __init__(self, dim: int) -> None:
        self.sum = np.zeros(dim, dtype=np.float64)
        self.sq_sum = np.zeros(dim, dtype=np.float64)
        self.count = np.zeros(dim, dtype=np.float64)

    def update(self, values: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        array = np.asarray(values, dtype=np.float32)
        valid = np.isfinite(array)
        if valid_mask is not None:
            valid &= np.asarray(valid_mask, dtype=bool)
        safe = np.where(valid, array, 0.0).astype(np.float64)
        self.sum += safe.sum(axis=0)
        self.sq_sum += np.square(safe).sum(axis=0)
        self.count += valid.sum(axis=0)

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        count = np.maximum(self.count, 1.0)
        mean = self.sum / count
        variance = np.maximum(self.sq_sum / count - np.square(mean), 1e-6)
        std = np.sqrt(variance)
        mean = np.where(self.count > 0, mean, 0.0)
        std = np.where(self.count > 0, std, 1.0)
        return mean.astype(np.float32), std.astype(np.float32)


def scalar_mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    array = np.asarray(values, dtype=np.float32)
    return float(array.mean()), float(max(array.std(), 1e-6))


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value


def save_normalization_stats(stats: dict[str, object], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_to_jsonable(stats), ensure_ascii=False, indent=2), encoding="utf-8")


def load_normalization_stats(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

