from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import FrameDataset, build_transform, fov_invalid_mask, load_json, samples_for_ids
from otoscope_vfm.patch_models import DinoV2PatchClassifier


MODEL_SPECS = [
    ("black_only_0.05", "results/patch_fov_prior/black_only_0.05/best.pt", "black_only", 0.05),
    ("black_only_0.1", "results/patch_fov_prior/black_only_0.1/best.pt", "black_only", 0.1),
    ("black_only_0.2", "results/patch_fov_prior/black_only_0.2/best.pt", "black_only", 0.2),
    ("black_bright_0.05", "results/patch_fov_prior/black_bright_0.05/best.pt", "black_bright", 0.05),
    ("black_bright_0.1", "results/patch_fov_prior/black_bright_0.1/best.pt", "black_bright", 0.1),
    ("black_bright_0.2", "results/patch_fov_prior/black_bright_0.2/best.pt", "black_bright", 0.2),
]
ANCHOR_MODEL = "black_bright_0.2"
FRAME_TYPES = ("most_confident", "average_confident", "least_confident")


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_", ".") else "_" for character in value)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_loader(samples: list[dict], batch_size: int, workers: int) -> DataLoader:
    dataset = FrameDataset(samples, build_transform(False, 224))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def load_model(checkpoint_path: str | Path, num_classes: int, device: torch.device) -> DinoV2PatchClassifier:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    validity_layers = tuple(int(item) for item in config.get("validity_layers", "").split(",") if item)
    model = DinoV2PatchClassifier(
        num_classes,
        config["mode"],
        validity_layers=validity_layers,
        include_final_in_validity=bool(config.get("include_final_in_validity", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def per_class_metrics(targets: list[int], probabilities: np.ndarray, labels: list[str], prefix: str) -> list[dict]:
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=list(range(len(labels))),
        zero_division=0,
    )
    targets_array = np.asarray(targets)
    rows = []
    for index, label in enumerate(labels):
        binary_targets = (targets_array == index).astype(int)
        try:
            auc = float(roc_auc_score(binary_targets, probabilities[:, index]))
        except ValueError:
            auc = math.nan
        rows.append(
            {
                "class_index": index,
                "class_name": label,
                f"{prefix}_support": int(support[index]),
                f"{prefix}_accuracy": float(recall[index]),
                f"{prefix}_precision": float(precision[index]),
                f"{prefix}_recall": float(recall[index]),
                f"{prefix}_f1": float(f1[index]),
                f"{prefix}_auc": auc,
            }
        )
    return rows


def merge_class_metrics(frame_rows: list[dict], video_rows: list[dict]) -> list[dict]:
    video_by_class = {row["class_index"]: row for row in video_rows}
    merged = []
    for frame_row in frame_rows:
        row = dict(frame_row)
        row.update({key: value for key, value in video_by_class[row["class_index"]].items() if key not in row})
        merged.append(row)
    return merged


def aggregate_video_rows(frame_rows: list[dict], labels: list[str]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in frame_rows:
        grouped[row["video_id"]].append(row)
    videos = []
    for video_id, rows in sorted(grouped.items()):
        probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
        mean_probability = probabilities.mean(axis=0)
        prediction = int(mean_probability.argmax())
        target = int(rows[0]["target"])
        videos.append(
            {
                "video_id": video_id,
                "target": target,
                "target_class": labels[target],
                "prediction": prediction,
                "prediction_class": labels[prediction],
                "num_frames": len(rows),
                "probabilities": mean_probability.tolist(),
                "target_probability": float(mean_probability[target]),
                "prediction_confidence": float(mean_probability[prediction]),
            }
        )
    return videos


def evaluate_model(
    model: DinoV2PatchClassifier,
    model_name: str,
    samples: list[dict],
    labels: list[str],
    device: torch.device,
    batch_size: int,
    workers: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    loader = make_loader(samples, batch_size, workers)
    frame_rows = []
    with torch.inference_mode():
        for batch_index, (images, targets, video_ids, paths) in enumerate(loader):
            output = model(images.to(device, non_blocking=True))
            probabilities = output.frame_log_probs.exp().cpu().numpy()
            for target, video_id, path, probability in zip(targets.tolist(), video_ids, paths, probabilities):
                prediction = int(probability.argmax())
                frame_rows.append(
                    {
                        "path": path,
                        "video_id": video_id,
                        "target": int(target),
                        "target_class": labels[int(target)],
                        "prediction": prediction,
                        "prediction_class": labels[prediction],
                        "probabilities": probability.tolist(),
                        "target_probability": float(probability[int(target)]),
                        "prediction_confidence": float(probability[prediction]),
                    }
                )
            if batch_index % 50 == 0:
                print(
                    json.dumps(
                        {
                            "event": "evaluation_progress",
                            "model": model_name,
                            "batch": batch_index + 1,
                            "total_batches": len(loader),
                        }
                    ),
                    flush=True,
                )
    video_rows = aggregate_video_rows(frame_rows, labels)
    frame_metrics = per_class_metrics(
        [row["target"] for row in frame_rows],
        np.asarray([row["probabilities"] for row in frame_rows]),
        labels,
        "frame",
    )
    video_metrics = per_class_metrics(
        [row["target"] for row in video_rows],
        np.asarray([row["probabilities"] for row in video_rows]),
        labels,
        "video",
    )
    return frame_rows, video_rows, merge_class_metrics(frame_metrics, video_metrics)


def select_anchor_videos(video_rows: list[dict], labels: list[str], per_group: int) -> list[dict]:
    selected = []
    for class_index, class_name in enumerate(labels):
        class_rows = [row for row in video_rows if row["target"] == class_index]
        correct = [row for row in class_rows if row["prediction"] == class_index]
        wrong = [row for row in class_rows if row["prediction"] != class_index]
        correct.sort(key=lambda row: row["target_probability"], reverse=True)
        wrong.sort(key=lambda row: row["prediction_confidence"], reverse=True)
        for outcome, rows in (("correct", correct[:per_group]), ("wrong", wrong[:per_group])):
            for rank, row in enumerate(rows, start=1):
                selected.append(
                    {
                        **row,
                        "selection_class_index": class_index,
                        "selection_class_name": class_name,
                        "selection_outcome": outcome,
                        "selection_rank": rank,
                    }
                )
    return selected


def select_anchor_frames(frame_rows: list[dict], video_row: dict) -> list[dict]:
    rows = [row for row in frame_rows if row["video_id"] == video_row["video_id"]]
    prediction = video_row["prediction"]
    confidences = np.asarray([row["probabilities"][prediction] for row in rows])
    choices = [
        ("most_confident", int(confidences.argmax())),
        ("least_confident", int(confidences.argmin())),
        ("average_confident", int(np.abs(confidences - confidences.mean()).argmin())),
    ]
    selected = []
    used: set[int] = set()
    for frame_type, index in choices:
        if index in used:
            continue
        used.add(index)
        selected.append(
            {
                **rows[index],
                "frame_type": frame_type,
                "anchor_video_prediction": prediction,
                "anchor_video_prediction_class": video_row["prediction_class"],
                "anchor_video_prediction_confidence": video_row["prediction_confidence"],
                "anchor_frame_confidence_for_video_prediction": float(confidences[index]),
                "selection_class_index": video_row["selection_class_index"],
                "selection_class_name": video_row["selection_class_name"],
                "selection_outcome": video_row["selection_outcome"],
                "selection_rank": video_row["selection_rank"],
            }
        )
    return selected


def save_heatmap(values: np.ndarray, output_path: Path, title: str, cmap: str = "viridis") -> None:
    plt.figure(figsize=(4, 4))
    plt.imshow(values.reshape(16, 16), cmap=cmap)
    plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_class_map(predictions: np.ndarray, output_path: Path, title: str, labels: list[str]) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(predictions.reshape(16, 16), cmap="tab20", vmin=0, vmax=max(19, len(labels) - 1))
    plt.title(title)
    colorbar = plt.colorbar(fraction=0.046, pad=0.04, ticks=list(range(len(labels))))
    colorbar.ax.set_yticklabels(labels)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def mask_grid_to_image(mask: np.ndarray, size: int = 224) -> Image.Image:
    patch_size = size // 16
    array = np.kron(mask.reshape(16, 16), np.ones((patch_size, patch_size), dtype=np.float32))
    return Image.fromarray((array * 255).astype(np.uint8), mode="L")


def save_fov_overlay(image: Image.Image, mask: np.ndarray, output_path: Path) -> None:
    base = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    overlay = Image.new("RGBA", base.size, (255, 0, 0, 0))
    alpha = mask_grid_to_image(mask).point(lambda value: 120 if value > 0 else 0)
    overlay.putalpha(alpha)
    composed = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(composed)
    patch_size = 14
    for row in range(16):
        for col in range(16):
            if mask[row * 16 + col] > 0:
                x0, y0 = col * patch_size, row * patch_size
                draw.rectangle([x0, y0, x0 + patch_size - 1, y0 + patch_size - 1], outline=(255, 0, 0, 170), width=1)
    composed.convert("RGB").save(output_path)


def fov_stats(values: np.ndarray, weights: np.ndarray, invalid_mask: np.ndarray) -> dict[str, float]:
    invalid = invalid_mask.astype(np.float32)
    valid = 1.0 - invalid
    invalid_count = max(float(invalid.sum()), 1.0)
    valid_count = max(float(valid.sum()), 1.0)
    return {
        "fov_invalid_patch_ratio": float(invalid.mean()),
        "validity_on_invalid": float((values * invalid).sum() / invalid_count),
        "validity_on_valid": float((values * valid).sum() / valid_count),
        "effective_weight_on_invalid": float((weights * invalid).sum()),
        "effective_weight_on_valid": float((weights * valid).sum()),
    }


def patch_report_for_frame(
    model: DinoV2PatchClassifier,
    model_name: str,
    mask_variant: str,
    frame: dict,
    labels: list[str],
    device: torch.device,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(frame["path"]).convert("RGB")
    image.save(output_dir / "original.png")
    include_bright = mask_variant == "black_bright"
    invalid_mask = fov_invalid_mask(image, include_bright=include_bright).cpu().numpy()
    save_fov_overlay(image, invalid_mask, output_dir / "fov_invalid_overlay.png")
    save_heatmap(invalid_mask, output_dir / "fov_invalid_mask.png", "FoV invalid mask", cmap="Reds")

    tensor = build_transform(False, 224)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(tensor)
    frame_probs = output.frame_log_probs.exp().squeeze(0).cpu().numpy()
    patch_probs = output.patch_logits.softmax(dim=-1).squeeze(0).cpu().numpy()
    patch_predictions = patch_probs.argmax(axis=1)
    patch_confidences = patch_probs.max(axis=1)
    weights = output.normalized_weights.squeeze(0).cpu().numpy()
    position_weights = output.position_weights.cpu().numpy()
    validity = output.validity.squeeze(0).cpu().numpy()

    save_class_map(patch_predictions, output_dir / "patch_predicted_class_map.png", "Patch predicted class", labels)
    save_heatmap(patch_confidences, output_dir / "patch_confidence_heatmap.png", "Patch confidence")
    save_heatmap(validity, output_dir / "validity_heatmap.png", "Validity")
    save_heatmap(weights, output_dir / "effective_weight_heatmap.png", "Effective aggregation weight")
    save_heatmap(position_weights, output_dir / "position_weight_heatmap.png", "Position weight")

    stats = fov_stats(validity, weights, invalid_mask)
    prediction = int(frame_probs.argmax())
    summary = {
        "model": model_name,
        "frame_prediction": labels[prediction],
        "frame_prediction_index": prediction,
        "frame_prediction_confidence": float(frame_probs[prediction]),
        "frame_true_probability": float(frame_probs[frame["target"]]),
        **stats,
    }

    table_path = output_dir / "patch_table.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as handle:
        probability_columns = [f"prob_{safe_name(label)}" for label in labels]
        fieldnames = [
            "patch_index",
            "patch_row",
            "patch_col",
            "is_fov_invalid",
            "patch_pred_class",
            "patch_pred_confidence",
            "patch_true_probability",
            "patch_anchor_video_pred_probability",
            "effective_weight",
            "position_weight",
            "validity",
            *probability_columns,
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, probabilities in enumerate(patch_probs):
            row = {
                "patch_index": index,
                "patch_row": index // 16,
                "patch_col": index % 16,
                "is_fov_invalid": int(invalid_mask[index] > 0),
                "patch_pred_class": labels[int(patch_predictions[index])],
                "patch_pred_confidence": float(patch_confidences[index]),
                "patch_true_probability": float(probabilities[frame["target"]]),
                "patch_anchor_video_pred_probability": float(probabilities[frame["anchor_video_prediction"]]),
                "effective_weight": float(weights[index]),
                "position_weight": float(position_weights[index]),
                "validity": float(validity[index]),
            }
            row.update({column: float(value) for column, value in zip(probability_columns, probabilities)})
            writer.writerow(row)
    with open(output_dir / "frame_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze FoV-prior patch models on common representative frames.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--output-dir", default="analysis/fov_prior_reports")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--videos-per-group", type=int, default=3)
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    data = load_json(args.train_json)
    split = load_json(args.split_json)
    labels = data["label_list"]
    samples = samples_for_ids(data, split["validation_video_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame_rows_by_model: dict[str, list[dict]] = {}
    video_rows_by_model: dict[str, list[dict]] = {}
    combined_metrics = []
    overall_rows = []
    models = {}

    for model_name, checkpoint_path, mask_variant, fov_weight in MODEL_SPECS:
        print(json.dumps({"event": "model_eval_start", "model": model_name}), flush=True)
        model = load_model(checkpoint_path, len(labels), device)
        models[model_name] = (model, mask_variant, fov_weight)
        frame_rows, video_rows, metrics_rows = evaluate_model(
            model, model_name, samples, labels, device, args.batch_size, args.workers
        )
        frame_rows_by_model[model_name] = frame_rows
        video_rows_by_model[model_name] = video_rows
        for row in metrics_rows:
            combined_metrics.append(
                {
                    "model": model_name,
                    "fov_mask_variant": mask_variant,
                    "fov_loss_weight": fov_weight,
                    **row,
                }
            )
        frame_probs = np.asarray([row["probabilities"] for row in frame_rows])
        video_probs = np.asarray([row["probabilities"] for row in video_rows])
        overall_rows.append(
            {
                "model": model_name,
                "fov_mask_variant": mask_variant,
                "fov_loss_weight": fov_weight,
                "frame_accuracy": float((frame_probs.argmax(axis=1) == np.asarray([row["target"] for row in frame_rows])).mean()),
                "video_accuracy": float((video_probs.argmax(axis=1) == np.asarray([row["target"] for row in video_rows])).mean()),
            }
        )
        print(json.dumps({"event": "model_eval_done", "model": model_name}), flush=True)

    anchor_videos = select_anchor_videos(video_rows_by_model[ANCHOR_MODEL], labels, args.videos_per_group)
    anchor_frames = []
    for video in anchor_videos:
        anchor_frames.extend(select_anchor_frames(frame_rows_by_model[ANCHOR_MODEL], video))

    summary_rows = []
    for frame in anchor_frames:
        class_name = safe_name(frame["selection_class_name"])
        outcome = frame["selection_outcome"]
        rank = str(frame["selection_rank"])
        frame_type = frame["frame_type"]
        for model_name, _, mask_variant, fov_weight in MODEL_SPECS:
            model, _, _ = models[model_name]
            frame_dir = output_root / model_name / "frames" / class_name / outcome / rank / frame_type
            summary = patch_report_for_frame(model, model_name, mask_variant, frame, labels, device, frame_dir)
            summary_rows.append(
                {
                    "model": model_name,
                    "fov_mask_variant": mask_variant,
                    "fov_loss_weight": fov_weight,
                    "selection_class_name": frame["selection_class_name"],
                    "selection_outcome": outcome,
                    "selection_rank": rank,
                    "frame_type": frame_type,
                    "video_id": frame["video_id"],
                    "frame_path": frame["path"],
                    "true_class": frame["target_class"],
                    "anchor_video_prediction": frame["anchor_video_prediction_class"],
                    "anchor_video_prediction_confidence": frame["anchor_video_prediction_confidence"],
                    "anchor_frame_confidence_for_video_prediction": frame[
                        "anchor_frame_confidence_for_video_prediction"
                    ],
                    "report_dir": str(frame_dir),
                    **summary,
                }
            )
    summary_dir = output_root / "summary"
    write_csv(summary_dir / "fov_prior_overall_metrics.csv", overall_rows)
    write_csv(summary_dir / "fov_prior_per_class_metrics.csv", combined_metrics)
    write_csv(summary_dir / "anchor_selected_videos.csv", [{**row, "probabilities": json.dumps(row["probabilities"])} for row in anchor_videos])
    write_csv(summary_dir / "anchor_selected_frames.csv", anchor_frames)
    write_csv(summary_dir / "frame_model_summaries.csv", summary_rows)
    print(json.dumps({"event": "analysis_done", "output_dir": str(output_root), "frames": len(anchor_frames)}), flush=True)


if __name__ == "__main__":
    main()
