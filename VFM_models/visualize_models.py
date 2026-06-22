import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import build_transform, labeled_samples, load_json
from otoscope_vfm.explain import Explanation, explain_image, resize_map
from otoscope_vfm.models import build_model


def load_checkpoint(path: str, device: torch.device) -> tuple[torch.nn.Module, dict, list[str]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"], config["initialization"], len(checkpoint["labels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, config, checkpoint["labels"]


def predict_video(
    model: torch.nn.Module,
    paths: list[str],
    transform,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            logits = model(torch.stack(images).to(device))
            probabilities.extend(logits.softmax(dim=1).cpu().numpy())
    return np.asarray(probabilities)


def choose_videos(samples: list[dict], prediction_csv: str, per_group: int, seed: int) -> list[dict]:
    by_id = {sample["video_ID"]: sample for sample in samples}
    groups = defaultdict(list)
    with open(prediction_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            target, prediction = int(row["target"]), int(row["prediction"])
            groups[(target, target == prediction)].append(row["video_id"])
    rng = np.random.default_rng(seed)
    selected = []
    for key in sorted(groups):
        ids = groups[key]
        rng.shuffle(ids)
        selected.extend(by_id[video_id] for video_id in ids[:per_group] if video_id in by_id)
    return selected


def frame_indices(probabilities: np.ndarray, target_class: int) -> dict[str, int]:
    scores = probabilities[:, target_class]
    mean_score = scores.mean()
    return {
        "high": int(scores.argmax()),
        "representative": int(np.abs(scores - mean_score).argmin()),
        "low": int(scores.argmin()),
    }


def plot_overlay(axis, image: np.ndarray, heatmap: np.ndarray, title: str) -> None:
    heatmap = resize_map(heatmap, image.shape[:2])
    axis.imshow(image)
    axis.imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def save_explanation(
    output_path: Path,
    image: np.ndarray,
    explanation: Explanation,
    labels: list[str],
    model_label: str,
) -> None:
    columns = 3 if explanation.attention_map is not None else 2
    figure, axes = plt.subplots(1, columns, figsize=(4 * columns, 4))
    axes = np.atleast_1d(axes)
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    plot_overlay(
        axes[1],
        image,
        explanation.class_map,
        f"Class-specific map\n{labels[explanation.target_class]}",
    )
    if explanation.attention_map is not None:
        plot_overlay(axes[2], image, explanation.attention_map, "Last-layer CLS attention")
    figure.suptitle(
        f"{model_label}: {labels[explanation.target_class]} "
        f"p={explanation.probabilities[explanation.target_class]:.3f}"
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_timeline(
    output_path: Path,
    probabilities: np.ndarray,
    target: int,
    labels: list[str],
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    for index, label in enumerate(labels):
        axis.plot(probabilities[:, index], label=label, linewidth=1)
    axis.axhline(probabilities[:, target].mean(), color="black", linestyle="--", linewidth=1)
    axis.set_xlabel("Listed frame index")
    axis.set_ylabel("Probability")
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend(ncol=4, fontsize=7)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_comparison(output_path: Path, image_paths: list[Path], labels: list[str]) -> None:
    images = [Image.open(path).convert("RGB") for path in image_paths]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (width, height * len(images)), "white")
    for index, image in enumerate(images):
        canvas.paste(image, (0, index * height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    for image in images:
        image.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM and transformer attribution visualizations.")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--output-dir", default="visualizations")
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--videos-per-group", type=int, default=1)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = [load_checkpoint(path, device) for path in args.checkpoints]
    labels = loaded[0][2]
    samples = labeled_samples(load_json(args.test_json))
    reference_dir = Path(args.checkpoints[args.reference_index]).parent
    selected = choose_videos(
        samples,
        str(reference_dir / "test_video_predictions.csv"),
        args.videos_per_group,
        args.seed,
    )
    if args.max_videos is not None:
        selected = selected[: args.max_videos]
    output_root = Path(args.output_dir)
    transform = build_transform(False)
    manifest = []

    for sample in selected:
        video_id = sample["video_ID"]
        target = sample["labels"].index(1)
        all_probabilities = []
        for model, config, _ in loaded:
            all_probabilities.append(
                predict_video(model, sample["hq_img_paths"], transform, device, args.batch_size)
            )
        reference_video_class = int(all_probabilities[args.reference_index].mean(axis=0).argmax())
        indices = frame_indices(all_probabilities[args.reference_index], reference_video_class)
        comparison_paths = defaultdict(list)
        for model_index, (model, config, _) in enumerate(loaded):
            model_label = f"{config['model']}_{config['initialization']}"
            video_prediction = int(all_probabilities[model_index].mean(axis=0).argmax())
            save_timeline(
                output_root / "timelines" / model_label / f"{video_id}.png",
                all_probabilities[model_index],
                video_prediction,
                labels,
                f"{video_id}: true={labels[target]}, predicted={labels[video_prediction]}",
            )
            for role, index in indices.items():
                path = sample["hq_img_paths"][index]
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
                explanation = explain_image(model, config["model"], tensor, video_prediction)
                destination = output_root / "explanations" / video_id / role / f"{model_label}.png"
                save_explanation(destination, rgb, explanation, labels, model_label)
                comparison_paths[role].append(destination)
                manifest.append(
                    {
                        "video_id": video_id,
                        "true_class": labels[target],
                        "model": model_label,
                        "video_prediction": labels[video_prediction],
                        "frame_role": role,
                        "frame_path": path,
                        "frame_probability": float(all_probabilities[model_index][index, video_prediction]),
                        "output_path": str(destination),
                    }
                )
        for role, paths in comparison_paths.items():
            save_comparison(output_root / "comparisons" / video_id / f"{role}.png", paths, labels)
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    print(f"videos={len(selected)} explanations={len(manifest)} output={output_root}")


if __name__ == "__main__":
    main()
