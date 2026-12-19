from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - keeps the script runnable without tqdm installed.
    tqdm = None


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import PROJECT_ROOT, add_project_paths

add_project_paths()
ROOT = PROJECT_ROOT

from scripts.data.torch_dataset import SummerMultiHorizonWeatherDataset
from scripts.features.normalization import load_normalization_stats, save_normalization_stats
from scripts.metrics import binary_event_metrics_np, macro_f1_np
from scripts.models import AeroGate, MaskedAeroGate


AUXILIARY_LOSS_WEIGHTS = {"flight": 0.25, "precip": 0.5}

TASK_DEFAULTS = {
    "flight": {
        "lr": 3e-4,
        "dropout": 0.2,
        "sampler_weight_power": 0.25,
        "group_dro_temperature": 2.0,
        "group_dro_tau": 50.0,
        "group_dro_strength": 0.25,
        "group_dro_max_factor": 3.0,
    },
    "precip": {
        "lr": 3e-4,
        "dropout": 0.1,
        "sampler_weight_power": 0.5,
        "group_dro_temperature": 5.0,
        "group_dro_tau": 10.0,
        "group_dro_strength": 0.75,
        "group_dro_max_factor": 3.0,
    },
}


def masked_ce_loss(logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    valid = valid_mask > 0
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], targets[valid].long())


def masked_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    valid = valid_mask > 0
    if not torch.any(valid):
        return logits.sum() * 0.0
    valid_logits = logits[valid]
    valid_targets = targets[valid].long()
    ce = F.cross_entropy(valid_logits, valid_targets, reduction="none")
    pt = torch.exp(-ce)
    focal = ((1.0 - pt).clamp(min=0.0) ** gamma) * ce
    return focal.mean()


def masked_classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    if loss_name == "ce":
        return masked_ce_loss(logits, targets, valid_mask)
    if loss_name == "focal":
        return masked_focal_loss(logits, targets, valid_mask, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss: {loss_name}")


def masked_binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    if loss_name == "ce":
        return bce.mean()
    if loss_name == "focal":
        pt = torch.exp(-bce)
        return (((1.0 - pt).clamp(min=0.0) ** focal_gamma) * bce).mean()
    raise ValueError(f"Unsupported loss: {loss_name}")


def masked_conditional_loss(
    conditional_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    """Average ordered conditional losses so deep rare stages are not diluted."""
    valid = (valid_mask > 0) & (targets >= 0)
    stage_losses = []
    for stage_index in range(conditional_logits.shape[-1]):
        stage_valid = valid & (targets >= stage_index)
        if not torch.any(stage_valid):
            continue
        stage_targets = (targets >= stage_index + 1).float()
        stage_losses.append(
            masked_binary_loss(
                conditional_logits[..., stage_index][stage_valid],
                stage_targets[stage_valid],
                loss_name=loss_name,
                focal_gamma=focal_gamma,
            )
        )
    if not stage_losses:
        return conditional_logits.sum() * 0.0
    return torch.stack(stage_losses).mean()


def output_classification_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task: str,
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    target_key = f"{task}_targets"
    valid_key = f"{task}_valid_mask"
    return masked_classification_loss(
        output[f"{task}_logits"],
        batch[target_key],
        batch[valid_key],
        loss_name,
        focal_gamma,
    )


def output_conditional_auxiliary_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task: str,
) -> torch.Tensor | None:
    conditional_key = f"{task}_conditional_logits"
    if conditional_key not in output:
        return None
    return masked_conditional_loss(
        output[conditional_key],
        batch[f"{task}_targets"],
        batch[f"{task}_valid_mask"],
        loss_name="ce",
        focal_gamma=0.0,
    )


def elementwise_classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    loss_name: str,
    focal_gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-target losses and their validity mask without reducing groups."""
    valid = (valid_mask > 0) & (targets >= 0)
    safe_targets = targets.clamp(min=0).long()
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        safe_targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    if loss_name == "ce":
        losses = ce
    elif loss_name == "focal":
        pt = torch.exp(-ce)
        losses = ((1.0 - pt).clamp(min=0.0) ** focal_gamma) * ce
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")
    return losses, valid


class ReliabilityShrunkGroupDRO:
    """Reliability-shrunk EMA risk reweighting over airport/class/horizon groups.

    Noisy airport-specific risks are pulled toward their class/horizon risk
    using n/(n+tau) before bounded entropic adversarial reweighting. The
    reweighting coefficients are detached from gradients.
    """

    def __init__(
        self,
        counts: torch.Tensor,
        ema: float = 0.05,
        temperature: float = 5.0,
        tau: float = 50.0,
        strength: float = 0.5,
        max_factor: float = 4.0,
        device: torch.device | None = None,
    ) -> None:
        if not 0 < ema <= 1:
            raise ValueError("Group DRO EMA must be in (0, 1]")
        if temperature < 0 or tau < 0 or not 0 <= strength <= 1 or max_factor < 1:
            raise ValueError("Invalid Group DRO hyperparameters")
        self.ema = float(ema)
        self.temperature = float(temperature)
        self.tau = float(tau)
        self.strength = float(strength)
        self.max_factor = float(max_factor)
        self.counts = torch.as_tensor(counts, dtype=torch.float32, device=device)
        self.group_risk = torch.zeros_like(self.counts)
        self.group_seen = torch.zeros_like(self.counts, dtype=torch.bool)
        self.class_risk = torch.zeros(self.counts.shape[1:], dtype=torch.float32, device=device)
        self.class_seen = torch.zeros_like(self.class_risk, dtype=torch.bool)

    @torch.no_grad()
    def _ema_update(self, storage: torch.Tensor, seen: torch.Tensor, indices: torch.Tensor, values: torch.Tensor) -> None:
        flat_storage = storage.view(-1)
        flat_seen = seen.view(-1)
        unique_indices, inverse = torch.unique(indices, return_inverse=True)
        sums = torch.zeros(len(unique_indices), dtype=values.dtype, device=values.device)
        occurrences = torch.zeros(len(unique_indices), dtype=values.dtype, device=values.device)
        sums.scatter_add_(0, inverse, values)
        occurrences.scatter_add_(0, inverse, torch.ones_like(values))
        means = sums / occurrences.clamp_min(1.0)
        old_values = flat_storage[unique_indices]
        updated = torch.where(
            flat_seen[unique_indices],
            (1.0 - self.ema) * old_values + self.ema * means,
            means,
        )
        flat_storage[unique_indices] = updated
        flat_seen[unique_indices] = True

    def loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        airport_ids: torch.Tensor,
        loss_name: str,
        focal_gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        losses, valid = elementwise_classification_loss(logits, targets, valid_mask, loss_name, focal_gamma)
        if not torch.any(valid):
            zero = logits.sum() * 0.0
            return zero, zero, zero, {"factor_mean": 1.0, "factor_max": 1.0, "factor_min": 1.0}

        num_horizons, num_classes = targets.shape[1], logits.shape[-1]
        airport_grid = airport_ids.long().unsqueeze(1).expand_as(targets)
        horizon_grid = torch.arange(num_horizons, device=targets.device).unsqueeze(0).expand_as(targets)
        valid_losses = losses[valid]
        valid_airports = airport_grid[valid]
        valid_horizons = horizon_grid[valid]
        valid_classes = targets[valid].long()
        class_indices = valid_horizons * num_classes + valid_classes
        group_indices = (valid_airports * num_horizons + valid_horizons) * num_classes + valid_classes

        with torch.no_grad():
            self._ema_update(self.class_risk, self.class_seen, class_indices, valid_losses.detach())
            self._ema_update(self.group_risk, self.group_seen, group_indices, valid_losses.detach())
            class_fallback = self.class_risk.unsqueeze(0).expand_as(self.group_risk)
            estimated_risk = torch.where(self.group_seen, self.group_risk, class_fallback)
            reliability = (
                (self.counts > 0).float()
                if self.tau == 0
                else self.counts / (self.counts + self.tau)
            )
            estimated_risk = reliability * estimated_risk + (1.0 - reliability) * class_fallback
            available = self.counts > 0
            risk_center = estimated_risk[available].mean() if torch.any(available) else estimated_risk.mean()
            factors = torch.exp(self.temperature * (estimated_risk - risk_center))
            factors = factors.clamp(min=1.0 / self.max_factor, max=self.max_factor)
            sample_factors = factors[valid_airports, valid_horizons, valid_classes]

        erm_loss = valid_losses.mean()
        robust_loss = (sample_factors * valid_losses).sum() / sample_factors.sum().clamp_min(1e-12)
        mixed_loss = (1.0 - self.strength) * erm_loss + self.strength * robust_loss
        diagnostics = {
            "factor_mean": float(sample_factors.mean().item()),
            "factor_max": float(sample_factors.max().item()),
            "factor_min": float(sample_factors.min().item()),
        }
        return mixed_loss, erm_loss, robust_loss, diagnostics

    def diagnostics(self) -> dict[str, object]:
        available = self.counts > 0
        class_fallback = self.class_risk.unsqueeze(0).expand_as(self.group_risk)
        risk = torch.where(self.group_seen, self.group_risk, class_fallback)
        reliability = (
            (self.counts > 0).float()
            if self.tau == 0
            else self.counts / (self.counts + self.tau)
        )
        risk = reliability * risk + (1.0 - reliability) * class_fallback
        values = risk[available].detach().cpu()
        return {
            "mode": "unshrunk" if self.tau == 0 else "shrunk",
            "ema": self.ema,
            "temperature": self.temperature,
            "tau": self.tau,
            "strength": self.strength,
            "max_factor": self.max_factor,
            "num_available_groups": int(available.sum().item()),
            "num_observed_groups": int((self.group_seen & available).sum().item()),
            "risk_min": float(values.min().item()) if values.numel() else 0.0,
            "risk_median": float(values.median().item()) if values.numel() else 0.0,
            "risk_max": float(values.max().item()) if values.numel() else 0.0,
        }


def event_ap(y, scores):
    """Step integral over recall, grouping tied scores before evaluating precision."""
    order = np.argsort(-scores, kind="stable")
    truth, ranked = y[order], scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    cumulative = np.cumsum(truth)[ends]
    if not cumulative[-1]:
        return 0.0
    return float(np.dot(np.diff(np.r_[0, cumulative]), cumulative / (ends + 1)) / cumulative[-1])


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str = "both",
    loss_name: str = "ce",
    focal_gamma: float = 2.0,
    use_conditional_auxiliary: bool = True,
) -> dict[str, float]:
    model.eval()
    tasks = ["flight", "precip"] if task == "both" else [task]
    buckets: dict[str, list[np.ndarray]] = {
        "flight_true": [],
        "flight_pred": [],
        "flight_persist": [],
        "flight_valid": [],
        "precip_true": [],
        "precip_pred": [],
        "precip_persist": [],
        "precip_valid": [],
        "flight_conditional_pred": [],
        "precip_conditional_pred": [],
        "airport_id": [],
    }
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        tensor_batch = {
            key: value.to(device, non_blocking=device.type == "cuda")
            for key, value in batch.items()
            if torch.is_tensor(value)
        }
        output = model(tensor_batch)
        for name in tasks:
            prob = output[f"{name}_logits"].softmax(-1)
            buckets.setdefault(f"{name}_score", []).append(prob[..., 2:].sum(-1).cpu().numpy())
        buckets["airport_id"].append(tensor_batch["airport_id"].cpu().numpy())
        losses = []
        if "flight" in tasks:
            losses.append(output_classification_loss(output, tensor_batch, "flight", loss_name, focal_gamma))
        if "precip" in tasks:
            losses.append(output_classification_loss(output, tensor_batch, "precip", loss_name, focal_gamma))
        if use_conditional_auxiliary:
            for task_name in tasks:
                auxiliary_loss = output_conditional_auxiliary_loss(output, tensor_batch, task_name)
                if auxiliary_loss is not None:
                    losses.append(AUXILIARY_LOSS_WEIGHTS[task_name] * auxiliary_loss)
        total_loss += float(torch.stack(losses).sum().item())
        total_batches += 1
        if "flight" in tasks:
            buckets["flight_true"].append(tensor_batch["flight_targets"].cpu().numpy())
            buckets["flight_pred"].append(output["flight_logits"].argmax(dim=-1).cpu().numpy())
            buckets["flight_persist"].append(
                tensor_batch["current_flight_category_id"].unsqueeze(1).expand_as(tensor_batch["flight_targets"]).cpu().numpy()
            )
            buckets["flight_valid"].append(tensor_batch["flight_valid_mask"].cpu().numpy())
            if "flight_conditional_logits" in output:
                buckets["flight_conditional_pred"].append(
                    (output["flight_conditional_logits"].sigmoid() >= 0.5).cpu().numpy()
                )
        if "precip" in tasks:
            buckets["precip_true"].append(tensor_batch["precip_targets"].cpu().numpy())
            buckets["precip_pred"].append(output["precip_logits"].argmax(dim=-1).cpu().numpy())
            buckets["precip_persist"].append(
                tensor_batch["current_precip_regime_id"].unsqueeze(1).expand_as(tensor_batch["precip_targets"]).cpu().numpy()
            )
            buckets["precip_valid"].append(tensor_batch["precip_valid_mask"].cpu().numpy())
            if "precip_conditional_logits" in output:
                buckets["precip_conditional_pred"].append(
                    (output["precip_conditional_logits"].sigmoid() >= 0.5).cpu().numpy()
                )

    metrics: dict[str, float] = {"loss": total_loss / max(total_batches, 1)}
    for metric_task, classes in [("flight", [0, 1, 2, 3]), ("precip", [0, 1, 2])]:
        if metric_task not in tasks:
            continue
        y_true = np.concatenate(buckets[f"{metric_task}_true"], axis=0)
        y_pred = np.concatenate(buckets[f"{metric_task}_pred"], axis=0)
        y_persist = np.concatenate(buckets[f"{metric_task}_persist"], axis=0)
        valid = np.concatenate(buckets[f"{metric_task}_valid"], axis=0).astype(bool)
        scores = np.concatenate(buckets[f"{metric_task}_score"])
        horizon_count = y_true.shape[1]
        acc_values = []
        f1_values = []
        persist_acc_values = []
        persist_f1_values = []
        event_name = "ifr_lifr" if metric_task == "flight" else "thunder"
        positive_classes = {2, 3} if metric_task == "flight" else {2}
        event_values: dict[str, list[float]] = {
            "precision": [],
            "pod": [],
            "f1": [],
            "far": [],
            "csi": [],
        }
        persistence_event_values: dict[str, list[float]] = {
            "precision": [],
            "pod": [],
            "f1": [],
            "far": [],
            "csi": [],
        }
        for horizon_index in range(horizon_count):
            mask = valid[:, horizon_index] & (y_true[:, horizon_index] >= 0)
            if not np.any(mask):
                continue
            yt = y_true[mask, horizon_index]
            yp = y_pred[mask, horizon_index]
            pp = y_persist[mask, horizon_index]
            key = f"{metric_task}_h{horizon_index}_{event_name}"
            metrics[key + "_average_precision"] = event_ap(yt >= 2, scores[mask, horizon_index])
            metrics[key + "_predicted_positive_rate"] = float((yp >= 2).mean())
            metrics[f"{metric_task}_h{horizon_index}_accuracy"] = float((yt == yp).mean())
            metrics[f"{metric_task}_h{horizon_index}_macro_f1"] = macro_f1_np(yt, yp, classes)
            metrics[f"{metric_task}_h{horizon_index}_persistence_accuracy"] = float((yt == pp).mean())
            metrics[f"{metric_task}_h{horizon_index}_persistence_macro_f1"] = macro_f1_np(yt, pp, classes)
            event_metrics = binary_event_metrics_np(yt, yp, positive_classes)
            persistence_event_metrics = binary_event_metrics_np(yt, pp, positive_classes)
            for metric_name in event_values:
                metrics[f"{metric_task}_h{horizon_index}_{event_name}_{metric_name}"] = event_metrics[metric_name]
                metrics[f"{metric_task}_h{horizon_index}_persistence_{event_name}_{metric_name}"] = (
                    persistence_event_metrics[metric_name]
                )
                event_values[metric_name].append(event_metrics[metric_name])
                persistence_event_values[metric_name].append(persistence_event_metrics[metric_name])
            acc_values.append(metrics[f"{metric_task}_h{horizon_index}_accuracy"])
            f1_values.append(metrics[f"{metric_task}_h{horizon_index}_macro_f1"])
            persist_acc_values.append(metrics[f"{metric_task}_h{horizon_index}_persistence_accuracy"])
            persist_f1_values.append(metrics[f"{metric_task}_h{horizon_index}_persistence_macro_f1"])
        metrics[f"{metric_task}_mean_accuracy"] = float(np.mean(acc_values)) if acc_values else 0.0
        metrics[f"{metric_task}_macro_f1"] = float(np.mean(f1_values)) if f1_values else 0.0
        metrics[f"{metric_task}_persistence_mean_accuracy"] = (
            float(np.mean(persist_acc_values)) if persist_acc_values else 0.0
        )
        metrics[f"{metric_task}_persistence_macro_f1"] = float(np.mean(persist_f1_values)) if persist_f1_values else 0.0
        metrics[f"{metric_task}_macro_f1_gain_vs_persistence"] = (
            metrics[f"{metric_task}_macro_f1"] - metrics[f"{metric_task}_persistence_macro_f1"]
        )
        for metric_name, values in event_values.items():
            metrics[f"{metric_task}_{event_name}_{metric_name}"] = float(np.mean(values)) if values else 0.0
        for metric_name, values in persistence_event_values.items():
            metrics[f"{metric_task}_persistence_{event_name}_{metric_name}"] = (
                float(np.mean(values)) if values else 0.0
            )
        airport_ids = np.concatenate(buckets["airport_id"], axis=0)
        airport_codes = getattr(loader.dataset, "airport_codes", None)
        for airport_id in np.unique(airport_ids):
            airport_code = str(airport_id) if airport_codes is None else str(airport_codes[int(airport_id)])
            airport_f1_values = []
            airport_event_values: dict[str, list[float]] = {
                "precision": [], "pod": [], "f1": [], "far": [], "csi": []
            }
            for horizon_index in range(horizon_count):
                airport_mask = (
                    valid[:, horizon_index]
                    & (y_true[:, horizon_index] >= 0)
                    & (airport_ids == airport_id)
                )
                if not np.any(airport_mask):
                    continue
                airport_true = y_true[airport_mask, horizon_index]
                airport_pred = y_pred[airport_mask, horizon_index]
                airport_f1_values.append(macro_f1_np(airport_true, airport_pred, classes))
                airport_event = binary_event_metrics_np(airport_true, airport_pred, positive_classes)
                for metric_name in airport_event_values:
                    airport_event_values[metric_name].append(airport_event[metric_name])
            metrics[f"{metric_task}_airport_{airport_code}_macro_f1"] = (
                float(np.mean(airport_f1_values)) if airport_f1_values else 0.0
            )
            for metric_name, values in airport_event_values.items():
                metrics[f"{metric_task}_airport_{airport_code}_{event_name}_{metric_name}"] = (
                    float(np.mean(values)) if values else 0.0
                )
        conditional_predictions = buckets[f"{metric_task}_conditional_pred"]
        if conditional_predictions:
            conditional_pred = np.concatenate(conditional_predictions, axis=0)
            stage_names = (
                ["mvfr_or_worse", "ifr_lifr_given_mvfr"]
                if metric_task == "flight"
                else ["precip_or_convective", "thunder_given_occurrence"]
            )
            for stage_index, stage_name in enumerate(stage_names[: conditional_pred.shape[-1]]):
                stage_values: dict[str, list[float]] = {
                    "precision": [], "pod": [], "f1": [], "far": [], "csi": []
                }
                for horizon_index in range(horizon_count):
                    stage_mask = (
                        valid[:, horizon_index]
                        & (y_true[:, horizon_index] >= stage_index)
                    )
                    if not np.any(stage_mask):
                        continue
                    stage_true = (y_true[stage_mask, horizon_index] >= stage_index + 1).astype(np.int64)
                    stage_pred = conditional_pred[stage_mask, horizon_index, stage_index].astype(np.int64)
                    stage_metrics = binary_event_metrics_np(stage_true, stage_pred, {1})
                    for metric_name in stage_values:
                        metrics[f"{metric_task}_h{horizon_index}_{stage_name}_{metric_name}"] = stage_metrics[metric_name]
                        stage_values[metric_name].append(stage_metrics[metric_name])
                for metric_name, values in stage_values.items():
                    metrics[f"{metric_task}_{stage_name}_{metric_name}"] = float(np.mean(values)) if values else 0.0
    metrics["mean_macro_f1"] = float(np.mean([metrics[f"{name}_macro_f1"] for name in tasks]))
    metrics["persistence_macro_f1"] = float(np.mean([metrics[f"{name}_persistence_macro_f1"] for name in tasks]))
    metrics["macro_f1_gain_vs_persistence"] = metrics["mean_macro_f1"] - metrics["persistence_macro_f1"]
    return metrics


def build_dataset(args, split: str, stats: dict[str, object] | None, max_samples: int | None):
    return SummerMultiHorizonWeatherDataset(
        root=args.root,
        split=split,
        target_table=args.target_table,
        horizons=args.horizons,
        history_window=args.history_window,
        metar_nominal_interval=args.metar_nominal_interval,
        grib_patch_size=args.grib_patch_size,
        airport_codes=None,
        max_samples=max_samples,
        normalization_stats=stats,
        output_format="tensor",
    )


def compute_multihorizon_sample_weights(dataset, task: str, power: float = 1.0) -> tuple[torch.Tensor, dict[str, object]]:
    """Compute automatic inverse-frequency sample weights for multi-horizon targets.

    Each anchor has labels at multiple horizons. The sample weight is the max
    class weight across valid horizon labels, so any rare event at 6/12/24h can
    increase the probability of sampling this anchor.
    """
    if task not in {"flight", "precip", "both"}:
        raise ValueError(f"Unsupported task for sampler: {task}")
    task_specs = []
    if task in {"flight", "both"}:
        task_specs.append(("flight", "flight_targets", "flight_valid_mask", 4))
    if task in {"precip", "both"}:
        task_specs.append(("precip", "precip_targets", "precip_valid_mask", 3))

    sample_weights = np.ones(len(dataset), dtype=np.float64)
    info: dict[str, object] = {"tasks": {}, "aggregation": "max_over_valid_horizons_and_tasks", "power": float(power)}
    for task_name, target_key, valid_key, num_classes in task_specs:
        targets = np.asarray(dataset._target_lookup[target_key], dtype=np.int64)
        valid = np.asarray(dataset._target_lookup[valid_key], dtype=bool) & (targets >= 0)
        counts = np.bincount(targets[valid], minlength=num_classes).astype(np.float64)
        safe_counts = np.maximum(counts, 1.0)
        class_weights = (safe_counts.sum() / safe_counts) ** float(power)
        class_weights = class_weights / np.mean(class_weights)

        per_task_weights = np.ones(len(dataset), dtype=np.float64)
        for class_index, class_weight in enumerate(class_weights):
            class_sample_mask = np.any(valid & (targets == class_index), axis=1)
            per_task_weights[class_sample_mask] = np.maximum(per_task_weights[class_sample_mask], class_weight)
        sample_weights = np.maximum(sample_weights, per_task_weights)
        info["tasks"][task_name] = {
            "class_counts": counts.astype(int).tolist(),
            "class_weights": class_weights.astype(float).tolist(),
        }

    sample_weights = sample_weights / max(float(sample_weights.mean()), 1e-12)
    info["sample_weight_min"] = float(sample_weights.min())
    info["sample_weight_mean"] = float(sample_weights.mean())
    info["sample_weight_max"] = float(sample_weights.max())
    return torch.as_tensor(sample_weights, dtype=torch.double), info


def compute_station_horizon_class_counts(dataset) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Count labels by training airport, forecast horizon, and class."""
    airport_ids = dataset.samples["airport_code"].astype(str).map(dataset.airport_to_id).to_numpy(dtype=np.int64)
    counts_by_task: dict[str, torch.Tensor] = {}
    info: dict[str, object] = {"source_split": "train", "horizons": list(dataset.horizons), "tasks": {}}
    for task_name, num_classes in (("flight", 4), ("precip", 3)):
        targets = np.asarray(dataset._target_lookup[f"{task_name}_targets"], dtype=np.int64)
        valid = np.asarray(dataset._target_lookup[f"{task_name}_valid_mask"], dtype=bool) & (targets >= 0)
        counts = np.zeros((dataset.num_airports, dataset.num_horizons, num_classes), dtype=np.float32)
        for horizon_index in range(dataset.num_horizons):
            mask = valid[:, horizon_index]
            np.add.at(counts[:, horizon_index, :], (airport_ids[mask], targets[mask, horizon_index]), 1.0)
        counts_by_task[task_name] = torch.from_numpy(counts)
        info["tasks"][task_name] = {
            "shape": list(counts.shape),
            "class_totals": counts.sum(axis=(0, 1)).astype(int).tolist(),
            "per_class_min": counts.min(axis=(0, 1)).astype(int).tolist(),
            "per_class_median": np.median(counts, axis=(0, 1)).astype(float).tolist(),
            "per_class_max": counts.max(axis=(0, 1)).astype(int).tolist(),
        }
    return counts_by_task, info


def build_loader(dataset, args, shuffle: bool, device: torch.device, sampler=None, batch_size: int | None = None) -> DataLoader:
    kwargs = {
        "batch_size": int(batch_size or args.batch_size),
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(dataset, **kwargs)


def move_tensor_batch(batch: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
        if torch.is_tensor(value)
    }


def default_output_path(root: Path, task: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT / "outputs" / f"{task}_{timestamp}.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AeroGate method on Flight or Precip."
    )
    parser.add_argument("--root", default=str(ROOT / "data" / "toy"))
    parser.add_argument("--target-table", default="targets_6h_12h_24h.parquet")
    parser.add_argument("--horizons", nargs="+", type=int, default=[6, 12, 24])
    parser.add_argument("--history-window", default="12h")
    parser.add_argument("--metar-nominal-interval", default="30min")
    parser.add_argument("--normalization", default="")
    parser.add_argument("--normalization-output", default="")
    parser.add_argument("--normalization-samples", type=int, default=4096)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--task", choices=["flight", "precip"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--grib-patch-size", type=int, default=15)
    parser.add_argument("--group-dro-ema", type=float, default=0.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="")
    parser.add_argument("--checkpoint-output", default="")
    parser.add_argument("--variant", choices=["full","local","regional","constant"], default="full")
    args = parser.parse_args()
    defaults = TASK_DEFAULTS[args.task]
    args.lr = defaults["lr"]
    args.dropout = defaults["dropout"]
    args.sampler_weight_power = defaults["sampler_weight_power"]
    args.group_dro_temperature = defaults["group_dro_temperature"]
    args.group_dro_tau = defaults["group_dro_tau"]
    args.group_dro_strength = defaults["group_dro_strength"]
    args.group_dro_max_factor = defaults["group_dro_max_factor"]
    args.loss = "focal"
    args.focal_gamma = 2.0
    args.root = Path(args.root)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if not args.output:
        args.output = str(default_output_path(args.root, f"{args.task}_aerogate_{args.variant}_{args.seed}"))
    device = torch.device(args.device)

    if args.normalization:
        stats = load_normalization_stats(args.normalization)
    else:
        with build_dataset(args, "train", None, args.max_train_samples) as fit_dataset:
            stats = fit_dataset.fit_normalization_stats(max_samples=args.normalization_samples)
        if args.normalization_output:
            save_normalization_stats(stats, args.normalization_output)

    train_set = build_dataset(args, "train", stats, args.max_train_samples)
    val_set = build_dataset(args, "validation", stats, args.max_val_samples)
    test_set = build_dataset(args, "test", stats, args.max_test_samples)
    try:
        sample = train_set[0]
        station_class_counts, station_class_count_info = compute_station_horizon_class_counts(train_set)
        masked = args.variant in ("local", "regional")
        constructor = MaskedAeroGate if masked else AeroGate
        model = constructor(
            **({"modalities": args.variant} if masked else {}),
            dynamic_gate=args.variant != "constant",
            awos_feature_dim=sample["awos_values"].shape[-1],
            metar_feature_dim=sample["metar_values"].shape[-1],
            grib_feature_dim=sample["grib_patch_values"].shape[0],
            grib_patch_size=sample["grib_patch_values"].shape[-1],
            airport_static_dim=sample["airport_static_features"].shape[-1],
            num_airports=train_set.num_airports,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
        active_tasks = [args.task]
        group_dro_controllers: dict[str, ReliabilityShrunkGroupDRO] = {
            args.task: ReliabilityShrunkGroupDRO(
                counts=station_class_counts[args.task],
                ema=args.group_dro_ema,
                temperature=args.group_dro_temperature,
                tau=args.group_dro_tau,
                strength=args.group_dro_strength,
                max_factor=args.group_dro_max_factor,
                device=device,
            )
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sample_weights, sampler_info = compute_multihorizon_sample_weights(
            train_set,
            task=args.task,
            power=args.sampler_weight_power,
        )
        sampler_info["enabled"] = True
        sampler_info["name"] = "inverse_frequency"
        sampler_info["num_samples"] = len(train_set)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_set),
            replacement=True,
        )
        print(json.dumps({"sampler": sampler_info}, ensure_ascii=False), flush=True)
        train_loader = build_loader(train_set, args, shuffle=True, device=device, sampler=sampler)
        val_loader = build_loader(val_set, args, shuffle=False, device=device)
        test_loader = build_loader(test_set, args, shuffle=False, device=device)

        history = []
        best_val = -math.inf
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0
        stopped_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = 0.0
            running_cls = 0.0
            running_erm_cls = 0.0
            running_robust_cls = 0.0
            running_group_factor_max = 0.0
            running_conditional_aux = 0.0
            batches = 0
            progress = train_loader
            if tqdm is not None:
                progress = tqdm(
                    train_loader,
                    desc=f"Epoch {epoch}/{args.epochs}",
                    unit="batch",
                    dynamic_ncols=True,
                    leave=False,
                )
            for batch in progress:
                tensor_batch = move_tensor_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                output = model(tensor_batch)
                losses = []
                cls_losses = []
                erm_cls_losses = []
                robust_cls_losses = []
                batch_factor_max = 1.0
                for task_name in active_tasks:
                    controller = group_dro_controllers.get(task_name)
                    if controller is None:
                        task_loss = output_classification_loss(
                            output, tensor_batch, task_name, args.loss, args.focal_gamma
                        )
                        task_erm_loss = task_loss
                        task_robust_loss = task_loss
                    else:
                        task_loss, task_erm_loss, task_robust_loss, group_diagnostics = controller.loss(
                            output[f"{task_name}_logits"],
                            tensor_batch[f"{task_name}_targets"],
                            tensor_batch[f"{task_name}_valid_mask"],
                            tensor_batch["airport_id"],
                            args.loss,
                            args.focal_gamma,
                        )
                        batch_factor_max = max(batch_factor_max, group_diagnostics["factor_max"])
                    cls_losses.append(task_loss)
                    erm_cls_losses.append(task_erm_loss)
                    robust_cls_losses.append(task_robust_loss)
                cls_loss = torch.stack(cls_losses).sum()
                erm_cls_loss = torch.stack(erm_cls_losses).sum()
                robust_cls_loss = torch.stack(robust_cls_losses).sum()
                losses.append(cls_loss)
                conditional_aux_losses = []
                for task_name in active_tasks:
                    auxiliary_loss = output_conditional_auxiliary_loss(output, tensor_batch, task_name)
                    if auxiliary_loss is not None:
                        conditional_aux_losses.append(AUXILIARY_LOSS_WEIGHTS[task_name] * auxiliary_loss)
                if conditional_aux_losses:
                    conditional_aux_loss = torch.stack(conditional_aux_losses).sum()
                    losses.append(conditional_aux_loss)
                else:
                    conditional_aux_loss = cls_loss.detach() * 0.0
                loss = torch.stack(losses).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                running += float(loss.item())
                running_cls += float(cls_loss.item())
                running_erm_cls += float(erm_cls_loss.item())
                running_robust_cls += float(robust_cls_loss.item())
                running_group_factor_max += float(batch_factor_max)
                running_conditional_aux += float(conditional_aux_loss.item())
                batches += 1
                if tqdm is not None:
                    progress.set_postfix(
                        train_loss=running / batches,
                        cls_loss=running_cls / batches,
                        robust_cls_loss=running_robust_cls / batches,
                        conditional_aux_loss=running_conditional_aux / batches,
                    )
            val_metrics = evaluate(
                model,
                val_loader,
                device,
                task=args.task,
                loss_name=args.loss,
                focal_gamma=args.focal_gamma,
                use_conditional_auxiliary=True,
            )
            row = {
                "epoch": epoch,
                "train_loss": running / max(batches, 1),
                "train_cls_loss": running_cls / max(batches, 1),
                "train_erm_cls_loss": running_erm_cls / max(batches, 1),
                "train_group_robust_cls_loss": running_robust_cls / max(batches, 1),
                "train_group_factor_max": running_group_factor_max / max(batches, 1),
                "train_conditional_aux_loss": running_conditional_aux / max(batches, 1),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if val_metrics["mean_macro_f1"] > best_val + args.early_stopping_min_delta:
                best_val = val_metrics["mean_macro_f1"]
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
                    stopped_epoch = epoch
                    print(
                        json.dumps(
                            {
                                "early_stopping": True,
                                "stopped_epoch": stopped_epoch,
                                "best_epoch": best_epoch,
                                "best_val_mean_macro_f1": best_val,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        test_metrics = evaluate(
            model,
            test_loader,
            device,
            task=args.task,
            loss_name=args.loss,
            focal_gamma=args.focal_gamma,
            use_conditional_auxiliary=True,
        )
        result = {
            "config": {
                "task": args.task,
                "model": "AeroGate", "variant": args.variant,
                "head_mode": "auxiliary",
                "loss": args.loss,
                "focal_gamma": args.focal_gamma,
                "lr": args.lr,
                "conditional_auxiliary_enabled": True,
                "conditional_auxiliary_loss_weights": {
                    task_name: AUXILIARY_LOSS_WEIGHTS[task_name] for task_name in active_tasks
                },
                "seed": args.seed,
                "early_stopping_patience": args.early_stopping_patience,
                "early_stopping_min_delta": args.early_stopping_min_delta,
                "horizons": args.horizons,
                "history_window": args.history_window,
                "metar_nominal_interval": args.metar_nominal_interval,
                "grib_patch_size": args.grib_patch_size,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "target_table": args.target_table,
                "normalization": args.normalization,
                "balanced_sampler": "inverse_frequency",
                "sampler_weight_power": args.sampler_weight_power,
                "group_dro_mode": "shrunk",
                "group_dro_ema": args.group_dro_ema,
                "group_dro_temperature": args.group_dro_temperature,
                "group_dro_tau": args.group_dro_tau,
                "group_dro_strength": args.group_dro_strength,
                "group_dro_max_factor": args.group_dro_max_factor,
                "max_train_samples": args.max_train_samples,
                "max_val_samples": args.max_val_samples,
                "max_test_samples": args.max_test_samples,
                "use_awos": True,
                "use_metar": True,
                "use_grib": True,
                "use_station_time_calibration": True,
                "use_airport_profile": True,
                "airport_profile_mode": "learned",
                "site_background_fusion": "conditional",
            },
            "train_samples": len(train_set),
            "validation_samples": len(val_set),
            "test_samples": len(test_set),
            "sampler": sampler_info,
            "station_horizon_class_counts": station_class_count_info,
            "group_dro": {
                task_name: controller.diagnostics()
                for task_name, controller in group_dro_controllers.items()
            },
            "feature_split": {
                "awos_station": [train_set.awos_feature_names[index] for index in train_set.awos_station_feature_indices.tolist()],
                "awos_wx": [train_set.awos_feature_names[index] for index in train_set.awos_wx_feature_indices.tolist()],
                "metar_station": [train_set.metar_feature_names[index] for index in train_set.metar_station_feature_indices.tolist()],
                "metar_wx": [train_set.metar_feature_names[index] for index in train_set.metar_wx_feature_indices.tolist()],
            },
            "best_epoch": best_epoch,
            "best_validation_mean_macro_f1": best_val,
            "stopped_epoch": stopped_epoch,
            "early_stopped": stopped_epoch > 0,
            "history": history,
            "test": test_metrics,
        }
        if args.checkpoint_output:
            checkpoint_path = Path(args.checkpoint_output)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": result["config"],
                    "feature_split": result["feature_split"],
                    "best_epoch": best_epoch,
                    "best_validation_mean_macro_f1": best_val,
                    "normalization_stats": stats,
                },
                checkpoint_path,
            )
            result["checkpoint_output"] = str(checkpoint_path)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"output": args.output, "test": test_metrics}, ensure_ascii=False), flush=True)
    finally:
        train_set.close()
        val_set.close()
        test_set.close()


if __name__ == "__main__":
    main()
