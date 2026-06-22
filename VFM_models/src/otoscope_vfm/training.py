from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import (
    FrameDataset,
    build_transform,
    class_weights,
    labeled_samples,
    load_json,
    samples_for_ids,
)
from .metrics import aggregate_predictions, save_evaluation
from .models import (
    build_model,
    configure_dinov2_frozen_blocks,
    optimizer_groups,
    parameter_counts,
    set_backbone_trainable,
    set_dinov2_frozen_modules_eval,
    set_frozen_backbone_eval,
)


@dataclass
class TrainConfig:
    model: str
    initialization: str
    train_json: str
    test_json: str
    split_json: str
    output_dir: str
    learning_rate: float
    head_lr_multiplier: float = 10.0
    epochs: int = 100
    batch_size: int = 64
    frames_per_video: int = 32
    workers: int = 8
    weight_decay: float = 0.01
    freeze_backbone_epochs: int = 2
    patience: int = 20
    minimum_epochs: int = 30
    warmup_epochs: int = 5
    minimum_lr_ratio: float = 0.01
    frozen_backbone_blocks: int = 0
    seed: int = 42
    image_size: int = 224
    amp: bool = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine_multiplier(
    scheduler_epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    minimum_lr_ratio: float,
) -> float:
    if warmup_epochs > 0 and scheduler_epoch < warmup_epochs:
        return (scheduler_epoch + 1) / warmup_epochs
    decay_steps = max(1, total_epochs - warmup_epochs - 1)
    progress = min(1.0, max(0.0, (scheduler_epoch - warmup_epochs) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum_lr_ratio + (1.0 - minimum_lr_ratio) * cosine


def make_loader(dataset: FrameDataset, config: TrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.workers,
        pin_memory=True,
        persistent_workers=config.workers > 0,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, dict, list[dict]]:
    model.eval()
    losses, targets, probabilities, video_ids = [], [], [], []
    with torch.inference_mode():
        for images, batch_targets, batch_video_ids, _ in loader:
            images = images.to(device, non_blocking=True)
            batch_targets = batch_targets.to(device, non_blocking=True)
            logits = model(images)
            losses.append(criterion(logits, batch_targets).item())
            targets.extend(batch_targets.cpu().tolist())
            probabilities.extend(logits.softmax(dim=1).cpu().tolist())
            video_ids.extend(batch_video_ids)
    metrics, rows = aggregate_predictions(targets, probabilities, video_ids)
    return float(np.mean(losses)), metrics, rows


def run_training(config: TrainConfig, evaluate_test: bool = True) -> dict:
    if not 0 <= config.warmup_epochs < config.epochs:
        raise ValueError("warmup_epochs must be >= 0 and smaller than epochs")
    if not 0 <= config.minimum_epochs <= config.epochs:
        raise ValueError("minimum_epochs must be between 0 and epochs")
    if not 0 <= config.minimum_lr_ratio <= 1:
        raise ValueError("minimum_lr_ratio must be between 0 and 1")
    seed_everything(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)
        handle.write("\n")

    train_data = load_json(config.train_json)
    test_data = load_json(config.test_json)
    split = load_json(config.split_json)
    labels = train_data["label_list"]
    train_samples = samples_for_ids(train_data, split["train_video_ids"])
    val_samples = samples_for_ids(train_data, split["validation_video_ids"])
    test_samples = labeled_samples(test_data)
    train_dataset = FrameDataset(
        train_samples,
        build_transform(True, config.image_size),
        config.frames_per_video,
        config.seed,
    )
    val_dataset = FrameDataset(val_samples, build_transform(False, config.image_size))
    test_dataset = FrameDataset(test_samples, build_transform(False, config.image_size))
    val_loader = make_loader(val_dataset, config, False)
    test_loader = make_loader(test_dataset, config, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config.model, config.initialization, len(labels)).to(device)
    if config.frozen_backbone_blocks and config.model != "dinov2_vitb14":
        raise ValueError("frozen_backbone_blocks is only supported for dinov2_vitb14")
    if config.model == "dinov2_vitb14":
        configure_dinov2_frozen_blocks(model, config.frozen_backbone_blocks)
    counts = parameter_counts(model)
    pretrained = config.initialization != "scratch"
    if pretrained and config.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, config.model, False)
    optimizer = AdamW(
        optimizer_groups(model, config.model, config.learning_rate, config.head_lr_multiplier),
        weight_decay=config.weight_decay,
    )
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda scheduler_epoch: warmup_cosine_multiplier(
            scheduler_epoch,
            config.epochs,
            config.warmup_epochs,
            config.minimum_lr_ratio,
        ),
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_samples, len(labels)).to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")

    history, best_score, best_epoch, stale = [], -1.0, -1, 0
    checkpoint_path = output_dir / "best.pt"
    print(
        json.dumps(
            {
                "event": "run_start",
                "device": str(device),
                "model": config.model,
                "initialization": config.initialization,
                "batch_size": config.batch_size,
                "train_videos": len(train_samples),
                "validation_videos": len(val_samples),
                "test_videos": len(test_samples),
                "frozen_backbone_blocks": config.frozen_backbone_blocks,
                **counts,
            }
        ),
        flush=True,
    )
    for epoch in range(config.epochs):
        epoch_start = time.perf_counter()
        if pretrained and epoch == config.freeze_backbone_epochs:
            set_backbone_trainable(model, config.model, True)
            if config.model == "dinov2_vitb14":
                configure_dinov2_frozen_blocks(model, config.frozen_backbone_blocks)
        train_dataset.resample(epoch)
        train_loader = make_loader(train_dataset, config, True)
        epoch_lrs = [group["lr"] for group in optimizer.param_groups]
        model.train()
        if pretrained and epoch < config.freeze_backbone_epochs:
            set_frozen_backbone_eval(model, config.model)
        elif config.model == "dinov2_vitb14":
            set_dinov2_frozen_modules_eval(model, config.frozen_backbone_blocks)
        train_losses = []
        print(
            json.dumps(
                {
                    "event": "epoch_start",
                    "epoch": epoch + 1,
                    "train_frames": len(train_dataset),
                    "train_batches": len(train_loader),
                }
            ),
            flush=True,
        )
        for batch_index, (images, targets, _, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())
            if batch_index == 0:
                memory = {}
                if device.type == "cuda":
                    memory = {
                        "cuda_allocated_gb": torch.cuda.memory_allocated() / 1024**3,
                        "cuda_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
                        "cuda_max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
                    }
                print(
                    json.dumps(
                        {
                            "event": "first_batch_complete",
                            "epoch": epoch + 1,
                            "batch_size": int(images.shape[0]),
                            **memory,
                        }
                    ),
                    flush=True,
                )
        val_loss, val_metrics, _ = evaluate(model, val_loader, device, criterion)
        score = val_metrics["video"]["macro_f1"]
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": val_loss,
            "validation_frame_accuracy": val_metrics["frame"]["accuracy"],
            "validation_video_accuracy": val_metrics["video"]["accuracy"],
            "validation_video_macro_f1": score,
            "backbone_lr": epoch_lrs[0],
            "head_lr": epoch_lrs[1],
            "epoch_seconds_including_validation": time.perf_counter() - epoch_start,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch + 1, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "labels": labels,
                    "epoch": best_epoch,
                    "validation_video_macro_f1": best_score,
                },
                checkpoint_path,
            )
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
    _, val_metrics, val_rows = evaluate(model, val_loader, device, criterion)
    save_evaluation(output_dir, "validation", val_metrics, val_rows)
    result = {"best_epoch": best_epoch, "best_validation_video_macro_f1": best_score, "validation": val_metrics}
    if evaluate_test:
        _, test_metrics, test_rows = evaluate(model, test_loader, device, criterion)
        save_evaluation(output_dir, "test", test_metrics, test_rows)
        result["test"] = test_metrics
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return result
