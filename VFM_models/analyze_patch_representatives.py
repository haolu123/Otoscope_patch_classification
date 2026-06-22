from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import FrameDataset, build_transform, labeled_samples, load_json, samples_for_ids
from otoscope_vfm.patch_models import DinoV2PatchClassifier


MODEL_SPECS = {
    "patch_uniform": "results/patch_ablation/patch_uniform/best.pt",
    "patch_validity": "results/patch_ablation/patch_validity/best.pt",
    "stage2_binary_smooth": "results/patch_stage2/smooth/b0.05_s0.01_p0_patch0/best.pt",
}


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_") else "_" for character in value)


def load_model(checkpoint_path: str | Path, num_classes: int, device: torch.device) -> DinoV2PatchClassifier:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mode = checkpoint["config"]["mode"]
    model = DinoV2PatchClassifier(num_classes, mode).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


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


def per_class_metrics(
    targets: list[int],
    probabilities: np.ndarray,
    labels: list[str],
    prefix: str,
) -> list[dict]:
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=list(range(len(labels))),
        zero_division=0,
    )
    rows = []
    targets_array = np.asarray(targets)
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
    merged = []
    by_class = {row["class_index"]: row for row in video_rows}
    for frame_row in frame_rows:
        row = dict(frame_row)
        row.update({key: value for key, value in by_class[row["class_index"]].items() if key not in row})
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


def select_videos(video_rows: list[dict], labels: list[str], per_group: int) -> list[dict]:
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


def select_frames_for_video(frame_rows: list[dict], video_row: dict) -> list[dict]:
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
                "video_prediction": prediction,
                "video_prediction_class": video_row["prediction_class"],
                "video_prediction_confidence": video_row["prediction_confidence"],
                "frame_confidence_for_video_prediction": float(confidences[index]),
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


def patch_report_for_frame(
    model: DinoV2PatchClassifier,
    frame: dict,
    labels: list[str],
    device: torch.device,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(frame["path"]).convert("RGB")
    image.save(output_dir / "original.png")
    tensor = build_transform(False, 224)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(tensor)
    patch_probs = output.patch_logits.softmax(dim=-1).squeeze(0).cpu().numpy()
    patch_predictions = patch_probs.argmax(axis=1)
    patch_confidences = patch_probs.max(axis=1)
    weights = output.normalized_weights.squeeze(0).cpu().numpy()
    if output.position_weights is None:
        position_weights = np.full_like(weights, 1.0 / len(weights))
    else:
        position_weights = output.position_weights.cpu().numpy()
    validity = None if output.validity is None else output.validity.squeeze(0).cpu().numpy()

    save_class_map(patch_predictions, output_dir / "patch_predicted_class_map.png", "Patch predicted class", labels)
    save_heatmap(patch_confidences, output_dir / "patch_confidence_heatmap.png", "Patch confidence")
    save_heatmap(weights, output_dir / "effective_weight_heatmap.png", "Effective aggregation weight")
    if validity is not None:
        save_heatmap(validity, output_dir / "validity_heatmap.png", "Validity")

    table_path = output_dir / "patch_table.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as handle:
        probability_columns = [f"prob_{safe_name(label)}" for label in labels]
        fieldnames = [
            "patch_index",
            "patch_row",
            "patch_col",
            "patch_pred_class",
            "patch_pred_confidence",
            "patch_true_probability",
            "patch_video_pred_probability",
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
                "patch_pred_class": labels[int(patch_predictions[index])],
                "patch_pred_confidence": float(patch_confidences[index]),
                "patch_true_probability": float(probabilities[frame["target"]]),
                "patch_video_pred_probability": float(probabilities[frame["video_prediction"]]),
                "effective_weight": float(weights[index]),
                "position_weight": float(position_weights[index]),
                "validity": "" if validity is None else float(validity[index]),
            }
            row.update({column: float(value) for column, value in zip(probability_columns, probabilities)})
            writer.writerow(row)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze representative patch predictions for selected patch models.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--output-dir", default="analysis/selected_video_patch_reports")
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
    combined_metrics = []
    combined_selected_videos = []
    combined_selected_frames = []
    manifest_rows = []

    for model_name, checkpoint_path in MODEL_SPECS.items():
        print(json.dumps({"event": "model_start", "model": model_name, "checkpoint": checkpoint_path}), flush=True)
        model_dir = output_root / model_name
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        shutil.copyfile(checkpoint_path, model_dir / "checkpoint_reference.txt") if False else None
        model = DinoV2PatchClassifier(len(labels), checkpoint["config"]["mode"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        frame_rows, video_rows, metrics_rows = evaluate_model(
            model,
            model_name,
            samples,
            labels,
            device,
            args.batch_size,
            args.workers,
        )
        for row in metrics_rows:
            combined_metrics.append({"model": model_name, **row})
        write_csv(model_dir / "per_class_metrics.csv", metrics_rows)
        write_csv(model_dir / "frame_predictions.csv", [{**row, "probabilities": json.dumps(row["probabilities"])} for row in frame_rows])
        write_csv(model_dir / "video_predictions.csv", [{**row, "probabilities": json.dumps(row["probabilities"])} for row in video_rows])

        selected_videos = select_videos(video_rows, labels, args.videos_per_group)
        model_selected_videos = []
        selected_frames = []
        for video in selected_videos:
            video_record = {"model": model_name, **video, "probabilities": json.dumps(video["probabilities"])}
            model_selected_videos.append(video_record)
            combined_selected_videos.append(video_record)
            selected_frames.extend(select_frames_for_video(frame_rows, video))

        for frame in selected_frames:
            class_name = safe_name(frame["target_class"])
            outcome = next(
                video["selection_outcome"]
                for video in selected_videos
                if video["video_id"] == frame["video_id"] and video["target"] == frame["target"]
            )
            frame_dir = (
                model_dir
                / "frames"
                / class_name
                / outcome
                / safe_name(frame["video_id"])
                / frame["frame_type"]
            )
            patch_report_for_frame(model, frame, labels, device, frame_dir)
            record = {
                "model": model_name,
                "class_name": frame["target_class"],
                "outcome": outcome,
                "video_id": frame["video_id"],
                "frame_type": frame["frame_type"],
                "frame_path": frame["path"],
                "true_class": frame["target_class"],
                "frame_prediction": frame["prediction_class"],
                "video_prediction": frame["video_prediction_class"],
                "video_prediction_confidence": frame["video_prediction_confidence"],
                "frame_confidence_for_video_prediction": frame["frame_confidence_for_video_prediction"],
                "report_dir": str(frame_dir),
            }
            combined_selected_frames.append(record)
            manifest_rows.append(record)
        write_csv(model_dir / "selected_videos.csv", model_selected_videos)
        write_csv(model_dir / "selected_frames.csv", [row for row in combined_selected_frames if row["model"] == model_name])
        print(json.dumps({"event": "model_done", "model": model_name, "selected_frames": len(selected_frames)}), flush=True)

    summary_dir = output_root / "summary"
    write_csv(summary_dir / "model_per_class_metrics.csv", combined_metrics)
    write_csv(summary_dir / "selected_videos.csv", combined_selected_videos)
    write_csv(summary_dir / "selected_frames.csv", combined_selected_frames)
    write_csv(summary_dir / "manifest.csv", manifest_rows)
    print(json.dumps({"event": "analysis_done", "output_dir": str(output_root)}), flush=True)


if __name__ == "__main__":
    main()
