import argparse
import csv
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
from otoscope_vfm.explain import ActivationCapture, QKVCapture, normalize_map, resize_map
from otoscope_vfm.models import build_model


def load_dino(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if config["model"] != "dinov2_vitb14":
        raise ValueError("This script requires a DINOv2 ViT-B/14 checkpoint")
    model = build_model(config["model"], config["initialization"], len(checkpoint["labels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["labels"]


def predict_video(model, paths: list[str], transform, device, batch_size: int) -> np.ndarray:
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            probabilities.extend(model(torch.stack(images).to(device)).softmax(dim=1).cpu().numpy())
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


def selected_frame_indices(probabilities: np.ndarray, predicted_class: int) -> dict[str, int]:
    scores = probabilities[:, predicted_class]
    return {
        "high": int(scores.argmax()),
        "representative": int(np.abs(scores - scores.mean()).argmin()),
        "low": int(scores.argmin()),
    }


def attention_mass_mask(attention: np.ndarray, mass: float) -> np.ndarray:
    flat = attention.reshape(-1)
    order = np.argsort(flat)[::-1]
    cumulative = np.cumsum(flat[order])
    count = int(np.searchsorted(cumulative, mass * flat.sum(), side="left")) + 1
    mask = np.zeros_like(flat, dtype=np.float32)
    mask[order[:count]] = 1
    return mask.reshape(attention.shape)


def pca_rgb(patch_features: torch.Tensor) -> np.ndarray:
    features = patch_features.detach().float().cpu()
    features = features - features.mean(dim=0, keepdim=True)
    _, _, components = torch.pca_lowrank(features, q=3, center=False)
    projected = features @ components[:, :3]
    for channel in range(3):
        values = projected[:, channel]
        if abs(values.min()) > abs(values.max()):
            projected[:, channel] *= -1
    projected = projected.numpy()
    low, high = np.percentile(projected, [1, 99], axis=0)
    projected = np.clip((projected - low) / np.maximum(high - low, 1e-8), 0, 1)
    side = int(np.sqrt(projected.shape[0]))
    return projected.reshape(side, side, 3)


def extract_semantics(model, image_tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    qkv_capture = QKVCapture(model, "dinov2_vitb14")
    feature_capture = ActivationCapture(model.backbone.norm)
    try:
        with torch.enable_grad():
            model(image_tensor)
        heads = qkv_capture.attention_heads()[0].detach().float().cpu()
        tokens = feature_capture.output
        assert tokens is not None
        patches = tokens[0, 1:, :]
        side = int(np.sqrt(heads.shape[-1]))
        return heads.reshape(heads.shape[0], side, side).numpy(), pca_rgb(patches)
    finally:
        qkv_capture.close()
        feature_capture.close()


def overlay(axis, image: np.ndarray, heatmap: np.ndarray, title: str, alpha: float = 0.5) -> None:
    axis.imshow(image)
    axis.imshow(resize_map(heatmap, image.shape[:2]), cmap="jet", alpha=alpha, vmin=0, vmax=1)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def save_panel(
    output_path: Path,
    image: np.ndarray,
    heads: np.ndarray,
    pca_map: np.ndarray,
    title: str,
) -> None:
    normalized_heads = np.asarray([normalize_map(torch.from_numpy(head)) for head in heads])
    mean_attention = heads.mean(axis=0)
    mean_attention /= max(mean_attention.sum(), 1e-12)
    max_attention = normalized_heads.max(axis=0)
    figure, axes = plt.subplots(4, 5, figsize=(18, 15))
    axes = axes.ravel()
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    for index, head in enumerate(normalized_heads):
        overlay(axes[index + 1], image, head, f"CLS attention head {index + 1}")
    overlay(axes[13], image, normalize_map(torch.from_numpy(mean_attention)), "Mean attention")
    overlay(axes[14], image, max_attention, "Max attention")
    for offset, mass in enumerate((0.6, 0.7, 0.8), start=15):
        mask = attention_mass_mask(mean_attention, mass)
        overlay(axes[offset], image, mask, f"Top {int(mass * 100)}% attention mass", alpha=0.45)
    axes[18].imshow(resize_map(pca_map.transpose(2, 0, 1)[0], image.shape[:2]), visible=False)
    pca_image = Image.fromarray((pca_map * 255).astype(np.uint8)).resize(
        (image.shape[1], image.shape[0]), Image.Resampling.BILINEAR
    )
    axes[18].imshow(pca_image)
    axes[18].set_title("Patch-feature PCA RGB")
    axes[18].axis("off")
    axes[19].axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DINOv2 semantic attention and patch-PCA panels.")
    parser.add_argument("--checkpoint", default="results/final/dinov2_vitb14_dinov2/best.pt")
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--output-dir", default="visualizations/dinov2_semantics")
    parser.add_argument("--videos-per-group", type=int, default=1)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = load_dino(args.checkpoint, device)
    samples = labeled_samples(load_json(args.test_json))
    selected = choose_videos(
        samples,
        str(Path(args.checkpoint).parent / "test_video_predictions.csv"),
        args.videos_per_group,
        args.seed,
    )
    if args.max_videos is not None:
        selected = selected[: args.max_videos]
    transform = build_transform(False)
    output_dir = Path(args.output_dir)
    manifest = []
    for sample in selected:
        probabilities = predict_video(model, sample["hq_img_paths"], transform, device, args.batch_size)
        target = sample["labels"].index(1)
        prediction = int(probabilities.mean(axis=0).argmax())
        for role, index in selected_frame_indices(probabilities, prediction).items():
            path = sample["hq_img_paths"][index]
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            heads, pca_map = extract_semantics(model, tensor)
            destination = output_dir / sample["video_ID"] / f"{role}.png"
            save_panel(
                destination,
                rgb,
                heads,
                pca_map,
                f"{sample['video_ID']} | true={labels[target]} | predicted={labels[prediction]} | {role}",
            )
            manifest.append(
                {
                    "video_id": sample["video_ID"],
                    "true_class": labels[target],
                    "prediction": labels[prediction],
                    "frame_role": role,
                    "frame_path": path,
                    "output_path": str(destination),
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    print(f"videos={len(selected)} panels={len(manifest)} output={output_dir}")


if __name__ == "__main__":
    main()

