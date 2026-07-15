from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import FoVFrameDataset, FrameDataset, build_transform, class_weights, labeled_samples, load_json, samples_for_ids
from .metrics import aggregate_predictions, save_evaluation
from .models import configure_dinov2_frozen_blocks, parameter_counts, set_dinov2_frozen_modules_eval
from .patch_models import DinoV2PatchClassifier, PatchModelOutput, patch_optimizer_groups
from .training import seed_everything, warmup_cosine_multiplier


def parse_validity_layers(value: str) -> tuple[int, ...]:
    if not value:
        return ()
    layers = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if len(set(layers)) != len(layers):
        raise ValueError(f"Duplicate validity layers are not allowed: {value}")
    return layers


@dataclass
class PatchTrainConfig:
    mode: str
    train_json: str
    test_json: str
    split_json: str
    output_dir: str
    backbone_lr: float = 1e-5
    head_lr: float = 1e-4
    epochs: int = 100
    batch_size: int = 64
    frames_per_video: int = 32
    workers: int = 8
    weight_decay: float = 0.01
    frozen_backbone_blocks: int = 8
    freeze_backbone_epochs: int = 2
    patience: int = 20
    minimum_epochs: int = 30
    warmup_epochs: int = 5
    minimum_lr_ratio: float = 0.01
    cls_loss_weight: float = 0.2
    coverage_loss_weight: float = 0.1
    target_coverage: float = 0.5
    binary_loss_weight: float = 0.0
    smooth_loss_weight: float = 0.0
    position_loss_weight: float = 0.0
    patch_loss_weight: float = 0.0
    fov_loss_weight: float = 0.0
    fov_coverage_loss_weight: float = 0.0
    target_valid_coverage: float = 0.3
    use_unknown_class: bool = False
    patch_relaxed_loss_weight: float = 0.0
    patch_relaxed_alpha: float = 0.2
    patch_relaxed_importance_mode: str = "effective_weight"
    patch_relaxed_mode: str = "mixed"
    unknown_budget_loss_weight: float = 0.0
    unknown_budget_lower: float = 0.0
    unknown_budget_upper: float = 1.0
    fov_mask_variant: str = "none"
    validity_layers: str = ""
    include_final_in_validity: bool = False
    seed: int = 42
    image_size: int = 224
    amp: bool = True


def make_loader(dataset: FrameDataset, config: PatchTrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.workers,
        pin_memory=True,
        persistent_workers=config.workers > 0,
    )


def compute_losses(
    output: PatchModelOutput,
    targets: torch.Tensor,
    class_weight: torch.Tensor,
    config: PatchTrainConfig,
    fov_invalid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    frame = F.nll_loss(output.frame_log_probs, targets, weight=class_weight)
    cls = output.frame_log_probs.new_zeros(())
    if config.mode == "patch_main":
        cls = F.cross_entropy(output.cls_logits, targets, weight=class_weight)
    coverage = output.frame_log_probs.new_zeros(())
    if output.validity is not None:
        if fov_invalid_mask is None or config.fov_coverage_loss_weight <= 0:
            coverage = (output.validity.mean() - config.target_coverage).square()
    binary = output.frame_log_probs.new_zeros(())
    smooth = output.frame_log_probs.new_zeros(())
    if output.validity is not None:
        binary = (output.validity * (1.0 - output.validity)).mean()
        grid_size = int(output.validity.shape[1] ** 0.5)
        validity_grid = output.validity.reshape(-1, grid_size, grid_size)
        horizontal = (validity_grid[:, :, 1:] - validity_grid[:, :, :-1]).abs().mean()
        vertical = (validity_grid[:, 1:, :] - validity_grid[:, :-1, :]).abs().mean()
        smooth = horizontal + vertical
    position = output.frame_log_probs.new_zeros(())
    if output.position_weights is not None:
        position = (
            output.position_weights.clamp_min(1e-8)
            * (output.position_weights.clamp_min(1e-8) * output.position_weights.numel()).log()
        ).sum()
    patch = output.frame_log_probs.new_zeros(())
    if output.patch_logits is not None and output.normalized_weights is not None:
        expanded_targets = targets[:, None].expand(-1, output.patch_logits.shape[1])
        patch_ce = F.cross_entropy(
            output.patch_logits.flatten(0, 1),
            expanded_targets.flatten(),
            weight=class_weight,
            reduction="none",
        ).reshape_as(output.normalized_weights)
        patch = (output.normalized_weights.detach() * patch_ce).sum(dim=1).mean()
    patch_relaxed = output.frame_log_probs.new_zeros(())
    unknown_budget = output.frame_log_probs.new_zeros(())
    unknown_budget_rate = output.frame_log_probs.new_zeros(())
    if config.patch_relaxed_loss_weight > 0 or config.unknown_budget_loss_weight > 0:
        if not config.use_unknown_class:
            raise ValueError("patch_relaxed_loss_weight or unknown_budget_loss_weight requires use_unknown_class")
        if output.patch_logits is None or output.normalized_weights is None:
            raise ValueError("patch relaxed or unknown budget loss requires patch logits and aggregation weights")
        if output.patch_logits.shape[-1] < 2:
            raise ValueError("patch relaxed or unknown budget loss requires at least one known class plus unknown")
        probabilities = output.patch_logits.softmax(dim=-1)
        true_probability = probabilities.gather(
            dim=2,
            index=targets[:, None, None].expand(-1, probabilities.shape[1], 1),
        ).squeeze(-1)
        unknown_probability = probabilities[:, :, -1]
        strict = -true_probability.clamp_min(1e-8).log()
        relaxed = -(true_probability + config.patch_relaxed_alpha * unknown_probability).clamp_min(1e-8).log()
        if config.patch_relaxed_importance_mode == "effective_weight":
            importance = (output.normalized_weights.detach() * output.normalized_weights.shape[1]).clamp(max=1.0)
        elif config.patch_relaxed_importance_mode == "validity":
            if output.validity is None:
                raise ValueError("validity importance mode requires validity output")
            importance = output.validity.detach()
        else:
            raise ValueError("patch_relaxed_importance_mode must be effective_weight or validity")
        if config.patch_relaxed_loss_weight > 0:
            if config.patch_relaxed_mode == "mixed":
                patch_relaxed = (importance * strict + (1.0 - importance) * relaxed).mean()
            elif config.patch_relaxed_mode == "relaxed_only":
                patch_relaxed = ((1.0 - importance) * relaxed).mean()
            elif config.patch_relaxed_mode == "unknown_hint":
                patch_relaxed = ((1.0 - importance) * -unknown_probability.clamp_min(1e-8).log()).mean()
            else:
                raise ValueError("patch_relaxed_mode must be mixed, relaxed_only, or unknown_hint")
        if config.unknown_budget_loss_weight > 0:
            low_importance = 1.0 - importance
            unknown_budget_rate = (low_importance * unknown_probability).sum() / low_importance.sum().clamp_min(1.0)
            unknown_budget = (
                F.relu(config.unknown_budget_lower - unknown_budget_rate).square()
                + F.relu(unknown_budget_rate - config.unknown_budget_upper).square()
            )
    fov = output.frame_log_probs.new_zeros(())
    if fov_invalid_mask is not None and output.validity is not None:
        invalid = fov_invalid_mask.to(output.validity.device, dtype=output.validity.dtype)
        invalid_count = invalid.sum(dim=1)
        has_invalid = invalid_count > 0
        per_image = (invalid * output.validity).sum(dim=1) / invalid_count.clamp_min(1.0)
        fov = (per_image * has_invalid.to(per_image.dtype)).sum() / has_invalid.sum().clamp_min(1).to(per_image.dtype)
    fov_coverage = output.frame_log_probs.new_zeros(())
    if fov_invalid_mask is not None and output.validity is not None:
        invalid = fov_invalid_mask.to(output.validity.device, dtype=output.validity.dtype)
        valid = 1.0 - invalid
        valid_count = valid.sum(dim=1)
        has_valid = valid_count > 0
        valid_coverage = (valid * output.validity).sum(dim=1) / valid_count.clamp_min(1.0)
        per_image = F.relu(config.target_valid_coverage - valid_coverage).square()
        fov_coverage = (
            per_image * has_valid.to(per_image.dtype)
        ).sum() / has_valid.sum().clamp_min(1).to(per_image.dtype)
    total = (
        frame
        + config.cls_loss_weight * cls
        + config.coverage_loss_weight * coverage
        + config.binary_loss_weight * binary
        + config.smooth_loss_weight * smooth
        + config.position_loss_weight * position
        + config.patch_loss_weight * patch
        + config.fov_loss_weight * fov
        + config.fov_coverage_loss_weight * fov_coverage
        + config.patch_relaxed_loss_weight * patch_relaxed
        + config.unknown_budget_loss_weight * unknown_budget
    )
    return {
        "total": total,
        "frame": frame,
        "cls": cls,
        "coverage": coverage,
        "binary": binary,
        "smooth": smooth,
        "position": position,
        "patch": patch,
        "fov": fov,
        "fov_coverage": fov_coverage,
        "patch_relaxed": patch_relaxed,
        "unknown_budget": unknown_budget,
        "unknown_budget_rate": unknown_budget_rate,
    }


def attention_statistics(
    output: PatchModelOutput,
    fov_invalid_mask: torch.Tensor | None = None,
    use_unknown_class: bool = False,
) -> dict[str, float]:
    stats: dict[str, float] = {}
    if output.validity is not None:
        stats["validity_mean"] = output.validity.mean().item()
        stats["validity_std"] = output.validity.std().item()
        stats["validity_above_0.5"] = (output.validity > 0.5).float().mean().item()
        stats["validity_below_0.1"] = (output.validity < 0.1).float().mean().item()
        stats["validity_above_0.9"] = (output.validity > 0.9).float().mean().item()
    if output.position_weights is not None:
        entropy = -(output.position_weights.clamp_min(1e-8) * output.position_weights.clamp_min(1e-8).log()).sum()
        stats["position_weight_entropy"] = entropy.item()
        stats["position_weight_max"] = output.position_weights.max().item()
        stats["position_weight_top10_sum"] = output.position_weights.topk(10).values.sum().item()
    if output.normalized_weights is not None:
        weights = output.normalized_weights.clamp_min(1e-8)
        stats["effective_weight_entropy"] = (-(weights * weights.log()).sum(dim=1).mean()).item()
        stats["effective_weight_max"] = weights.max(dim=1).values.mean().item()
    if use_unknown_class and output.patch_logits is not None and output.patch_logits.shape[-1] > 0:
        patch_probabilities = output.patch_logits.softmax(dim=-1)
        stats["patch_unknown_probability_mean"] = patch_probabilities[:, :, -1].mean().item()
        if output.normalized_weights is not None:
            importance = (output.normalized_weights.detach() * output.normalized_weights.shape[1]).clamp(max=1.0)
            high = importance >= 0.5
            low = importance < 0.5
            unknown = patch_probabilities[:, :, -1]
            if high.any():
                stats["patch_unknown_on_high_importance"] = unknown[high].mean().item()
            if low.any():
                stats["patch_unknown_on_low_importance"] = unknown[low].mean().item()
        if output.frame_log_probs.shape[-1] == output.patch_logits.shape[-1]:
            frame_probabilities = output.frame_log_probs.exp()
            stats["frame_unknown_probability_mean"] = frame_probabilities[:, -1].mean().item()
            stats["frame_unknown_argmax_rate"] = (
                frame_probabilities.argmax(dim=1) == frame_probabilities.shape[1] - 1
            ).float().mean().item()
    if fov_invalid_mask is not None:
        invalid = fov_invalid_mask.to(output.frame_log_probs.device)
        stats["fov_invalid_patch_ratio"] = invalid.mean().item()
        if output.validity is not None:
            validity = output.validity
            invalid_count = invalid.sum().clamp_min(1.0)
            valid_count = (1.0 - invalid).sum().clamp_min(1.0)
            stats["fov_validity_on_invalid"] = (validity * invalid).sum().item() / invalid_count.item()
            stats["fov_validity_on_valid"] = (validity * (1.0 - invalid)).sum().item() / valid_count.item()
            stats["fov_invalid_coverage"] = stats["fov_validity_on_invalid"]
            stats["fov_valid_coverage"] = stats["fov_validity_on_valid"]
            stats["fov_validity_gap"] = stats["fov_validity_on_valid"] - stats["fov_validity_on_invalid"]
            valid_patch_fraction = 1.0 - invalid
            valid_patch_count = valid_patch_fraction.sum().clamp_min(1.0)
            stats["fov_valid_patch_fraction_over_0.1"] = (
                ((validity > 0.1).float() * valid_patch_fraction).sum().item() / valid_patch_count.item()
            )
            stats["fov_valid_patch_fraction_over_0.5"] = (
                ((validity > 0.5).float() * valid_patch_fraction).sum().item() / valid_patch_count.item()
            )
        if output.normalized_weights is not None:
            weights = output.normalized_weights
            stats["fov_effective_weight_on_invalid"] = (weights * invalid).sum(dim=1).mean().item()
            stats["fov_effective_weight_on_valid"] = (weights * (1.0 - invalid)).sum(dim=1).mean().item()
    return stats


def evaluate(
    model: DinoV2PatchClassifier,
    loader: DataLoader,
    device: torch.device,
    class_weight: torch.Tensor,
    config: PatchTrainConfig,
) -> tuple[dict[str, float], dict, list[dict]]:
    model.eval()
    loss_names = (
        "total",
        "frame",
        "cls",
        "coverage",
        "binary",
        "smooth",
        "position",
        "patch",
        "fov",
        "fov_coverage",
        "patch_relaxed",
        "unknown_budget",
        "unknown_budget_rate",
    )
    losses: dict[str, list[float]] = {name: [] for name in loss_names}
    statistics: dict[str, list[float]] = {}
    targets, probabilities, video_ids = [], [], []
    with torch.inference_mode():
        for batch in loader:
            images, batch_targets, batch_video_ids = batch[0], batch[1], batch[2]
            fov_mask = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
            images = images.to(device, non_blocking=True)
            batch_targets = batch_targets.to(device, non_blocking=True)
            output = model(images)
            batch_losses = compute_losses(output, batch_targets, class_weight, config, fov_mask)
            for name, loss in batch_losses.items():
                losses[name].append(loss.item())
            for name, value in attention_statistics(output, fov_mask, config.use_unknown_class).items():
                statistics.setdefault(name, []).append(value)
            targets.extend(batch_targets.cpu().tolist())
            probabilities.extend(output.frame_log_probs.exp().cpu().tolist())
            video_ids.extend(batch_video_ids)
    metrics, rows = aggregate_predictions(targets, probabilities, video_ids)
    means = {f"{name}_loss": float(np.mean(values)) for name, values in losses.items()}
    means.update({name: float(np.mean(values)) for name, values in statistics.items()})
    return means, metrics, rows


def run_patch_training(config: PatchTrainConfig, evaluate_test: bool = False) -> dict:
    regularization_weights = (
        config.binary_loss_weight,
        config.smooth_loss_weight,
        config.position_loss_weight,
        config.patch_loss_weight,
        config.fov_loss_weight,
        config.fov_coverage_loss_weight,
        config.patch_relaxed_loss_weight,
        config.unknown_budget_loss_weight,
    )
    if any(weight < 0 for weight in regularization_weights):
        raise ValueError("Second-stage loss weights must be non-negative")
    if any(weight > 0 for weight in regularization_weights) and config.mode != "patch_validity":
        raise ValueError("Second-stage constraints are defined for Patch C mode: patch_validity")
    if config.fov_mask_variant not in ("none", "black_only", "black_bright"):
        raise ValueError("fov_mask_variant must be none, black_only, or black_bright")
    use_fov = config.fov_loss_weight > 0 or config.fov_coverage_loss_weight > 0
    if use_fov and config.fov_mask_variant == "none":
        raise ValueError("fov_mask_variant must be set when fov_loss_weight > 0")
    if config.patch_relaxed_alpha < 0 or config.patch_relaxed_alpha > 1:
        raise ValueError("patch_relaxed_alpha must be in [0, 1]")
    if not (0 <= config.unknown_budget_lower <= config.unknown_budget_upper <= 1):
        raise ValueError("unknown budget lower and upper must satisfy 0 <= lower <= upper <= 1")
    if config.patch_relaxed_importance_mode not in ("effective_weight", "validity"):
        raise ValueError("patch_relaxed_importance_mode must be effective_weight or validity")
    if config.patch_relaxed_mode not in ("mixed", "relaxed_only", "unknown_hint"):
        raise ValueError("patch_relaxed_mode must be mixed, relaxed_only, or unknown_hint")
    validity_layers = parse_validity_layers(config.validity_layers)
    if validity_layers and config.mode not in ("patch_validity", "patch_main"):
        raise ValueError("validity_layers can only be used with validity-gated patch modes")
    seed_everything(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)
        handle.write("\n")

    train_data, test_data, split = load_json(config.train_json), load_json(config.test_json), load_json(config.split_json)
    labels = train_data["label_list"]
    model_num_classes = len(labels) + int(config.use_unknown_class)
    train_samples = samples_for_ids(train_data, split["train_video_ids"])
    val_samples = samples_for_ids(train_data, split["validation_video_ids"])
    test_samples = labeled_samples(test_data)
    dataset_class = FoVFrameDataset if use_fov else FrameDataset
    dataset_kwargs = {}
    if use_fov:
        dataset_kwargs = {
            "include_bright": config.fov_mask_variant == "black_bright",
            "image_size": config.image_size,
        }
    train_dataset = dataset_class(
        train_samples,
        build_transform(True, config.image_size),
        config.frames_per_video,
        config.seed,
        **dataset_kwargs,
    )
    val_loader = make_loader(
        dataset_class(val_samples, build_transform(False, config.image_size), **dataset_kwargs),
        config,
        False,
    )
    test_loader = make_loader(FrameDataset(test_samples, build_transform(False, config.image_size)), config, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DinoV2PatchClassifier(
        model_num_classes,
        config.mode,
        validity_layers=validity_layers,
        include_final_in_validity=config.include_final_in_validity,
    ).to(device)
    configure_dinov2_frozen_blocks(model, config.frozen_backbone_blocks)
    optimizer = AdamW(patch_optimizer_groups(model, config.backbone_lr, config.head_lr), weight_decay=config.weight_decay)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: warmup_cosine_multiplier(epoch, config.epochs, config.warmup_epochs, config.minimum_lr_ratio),
    )
    weights = class_weights(train_samples, len(labels))
    if config.use_unknown_class:
        weights = torch.cat([weights, weights.new_tensor([1.0])])
    weights = weights.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")
    history, best_score, best_epoch, stale = [], -1.0, -1, 0
    checkpoint_path = output_dir / "best.pt"
    print(json.dumps({"event": "run_start", "mode": config.mode, "device": str(device), **parameter_counts(model)}), flush=True)

    for epoch in range(config.epochs):
        epoch_start = time.perf_counter()
        train_dataset.resample(epoch)
        train_loader = make_loader(train_dataset, config, True)
        model.train()
        set_dinov2_frozen_modules_eval(model, config.frozen_backbone_blocks)
        if epoch < config.freeze_backbone_epochs:
            model.backbone.eval()
        loss_names = (
            "total",
            "frame",
            "cls",
            "coverage",
            "binary",
            "smooth",
            "position",
            "patch",
            "fov",
            "fov_coverage",
            "patch_relaxed",
            "unknown_budget",
            "unknown_budget_rate",
        )
        train_losses: dict[str, list[float]] = {name: [] for name in loss_names}
        print(json.dumps({"event": "epoch_start", "epoch": epoch + 1, "train_frames": len(train_dataset), "train_batches": len(train_loader)}), flush=True)
        for batch_index, batch in enumerate(train_loader):
            images, targets = batch[0], batch[1]
            fov_mask = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.amp and device.type == "cuda"):
                output = model(images)
                losses = compute_losses(output, targets, weights, config, fov_mask)
            scaler.scale(losses["total"]).backward()
            if epoch < config.freeze_backbone_epochs:
                for parameter in model.backbone.parameters():
                    parameter.grad = None
            scaler.step(optimizer)
            scaler.update()
            for name, loss in losses.items():
                train_losses[name].append(loss.item())
            if batch_index == 0:
                print(json.dumps({"event": "first_batch_complete", "epoch": epoch + 1, "batch_size": len(images), "cuda_max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0}), flush=True)
        validation_losses, validation_metrics, _ = evaluate(model, val_loader, device, weights, config)
        score = validation_metrics["video"]["macro_f1"]
        row = {
            "epoch": epoch + 1,
            **{f"train_{name}_loss": float(np.mean(values)) for name, values in train_losses.items()},
            **{f"validation_{name}": value for name, value in validation_losses.items()},
            "validation_frame_accuracy": validation_metrics["frame"]["accuracy"],
            "validation_video_accuracy": validation_metrics["video"]["accuracy"],
            "validation_video_macro_f1": score,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "epoch_seconds_including_validation": time.perf_counter() - epoch_start,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch + 1, 0
            checkpoint_labels = labels + ["unknown"] if config.use_unknown_class else labels
            torch.save({"model_state": model.state_dict(), "config": asdict(config), "labels": checkpoint_labels, "epoch": best_epoch, "validation_video_macro_f1": best_score}, checkpoint_path)
        else:
            stale += 1
            if epoch + 1 >= config.minimum_epochs and stale >= config.patience:
                break
        scheduler.step()

    with open(output_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val_losses, val_metrics, val_rows = evaluate(model, val_loader, device, weights, config)
    save_evaluation(output_dir, "validation", val_metrics, val_rows)
    result = {"mode": config.mode, "best_epoch": best_epoch, "best_validation_video_macro_f1": best_score, "validation": val_metrics, "validation_model_statistics": val_losses}
    if model.position_logits is not None:
        position_weights = model.position_logits.softmax(dim=0).detach().cpu().reshape(16, 16).tolist()
        with open(output_dir / "position_weights.json", "w", encoding="utf-8") as handle:
            json.dump(position_weights, handle, indent=2)
            handle.write("\n")
    if evaluate_test:
        test_losses, test_metrics, test_rows = evaluate(model, test_loader, device, weights, config)
        save_evaluation(output_dir, "test", test_metrics, test_rows)
        result.update({"test": test_metrics, "test_model_statistics": test_losses})
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return result
