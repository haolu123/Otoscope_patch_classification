from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import FrameDataset, build_transform, load_json, samples_for_ids
from otoscope_vfm.patch_models import DinoV2PatchClassifier


def parse_layers(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def load_model(checkpoint_path: Path, num_classes: int, device: torch.device) -> DinoV2PatchClassifier:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = DinoV2PatchClassifier(
        num_classes,
        config["mode"],
        validity_layers=parse_layers(config.get("validity_layers", "")),
        include_final_in_validity=bool(config.get("include_final_in_validity", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def macro_auc(targets: list[int], probabilities: np.ndarray, num_classes: int) -> float:
    try:
        return float(
            roc_auc_score(
                targets,
                probabilities,
                labels=list(range(num_classes)),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        return float("nan")


def aggregate_video(
    targets: list[int],
    probabilities: np.ndarray,
    video_ids: list[str],
) -> tuple[list[int], np.ndarray]:
    grouped: dict[str, list[int]] = {}
    grouped_probs: dict[str, list[np.ndarray]] = {}
    for target, probability, video_id in zip(targets, probabilities, video_ids):
        grouped.setdefault(video_id, []).append(target)
        grouped_probs.setdefault(video_id, []).append(probability)
    video_targets = []
    video_probabilities = []
    for video_id in sorted(grouped):
        video_targets.append(grouped[video_id][0])
        video_probabilities.append(np.asarray(grouped_probs[video_id]).mean(axis=0))
    return video_targets, np.asarray(video_probabilities)


def evaluate_checkpoint(
    checkpoint_path: Path,
    group: str,
    run_root: Path,
    samples: list[dict],
    labels: list[str],
    batch_size: int,
    workers: int,
    device: torch.device,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    del checkpoint
    model = load_model(checkpoint_path, len(labels), device)
    dataset = FrameDataset(samples, build_transform(False, int(config.get("image_size", 224))))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    targets: list[int] = []
    video_ids: list[str] = []
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for images, batch_targets, batch_video_ids, _paths in loader:
            output = model(images.to(device, non_blocking=True))
            batch_probabilities = output.frame_log_probs.exp().cpu().numpy()
            targets.extend(batch_targets.tolist())
            video_ids.extend(batch_video_ids)
            probabilities.extend(batch_probabilities.tolist())
    frame_probabilities = np.asarray(probabilities)
    frame_predictions = frame_probabilities.argmax(axis=1)
    video_targets, video_probabilities = aggregate_video(targets, frame_probabilities, video_ids)
    video_predictions = video_probabilities.argmax(axis=1)
    return {
        "group": group,
        "run": str(checkpoint_path.parent.relative_to(run_root)),
        "validity_layers": config.get("validity_layers", ""),
        "include_final_in_validity": bool(config.get("include_final_in_validity", False)),
        "fov_mask_variant": config.get("fov_mask_variant", "none"),
        "fov_loss_weight": config.get("fov_loss_weight", 0.0),
        "best_epoch": torch.load(checkpoint_path, map_location="cpu", weights_only=False)["epoch"],
        "frame_accuracy": float(accuracy_score(targets, frame_predictions)),
        "frame_macro_f1": float(f1_score(targets, frame_predictions, average="macro", zero_division=0)),
        "frame_macro_auc": macro_auc(targets, frame_probabilities, len(labels)),
        "video_accuracy": float(accuracy_score(video_targets, video_predictions)),
        "video_macro_f1": float(f1_score(video_targets, video_predictions, average="macro", zero_division=0)),
        "video_macro_auc": macro_auc(video_targets, video_probabilities, len(labels)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute frame/video macro-AUC for gate-layer experiments.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default="results/patch_gate_layers_auc_summary.csv")
    args = parser.parse_args()

    data = load_json(args.train_json)
    split = load_json(args.split_json)
    labels = data["label_list"]
    samples = samples_for_ids(data, split["validation_video_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = [
        ("gate_only", Path("results/patch_gate_layers")),
        ("gate_fov", Path("results/patch_gate_layers_fov")),
    ]
    rows = []
    for group, root in roots:
        for checkpoint_path in sorted(root.glob("*/*/best.pt")):
            print(json.dumps({"event": "eval_start", "group": group, "checkpoint": str(checkpoint_path)}), flush=True)
            rows.append(
                evaluate_checkpoint(
                    checkpoint_path,
                    group,
                    root,
                    samples,
                    labels,
                    args.batch_size,
                    args.workers,
                    device,
                )
            )
            print(json.dumps({"event": "eval_done", "group": group, "run": rows[-1]["run"]}), flush=True)
    rows.sort(key=lambda row: (row["video_macro_f1"], row["video_macro_auc"]), reverse=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
