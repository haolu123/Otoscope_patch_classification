from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_fov_prior_representatives import load_model, safe_name
from otoscope_vfm.data import build_transform, fov_invalid_mask, label_index, labeled_samples, load_json


DEFAULT_RUN_DIR = (
    "results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/"
    "relaxed_only_alpha_0p85_weight_0p85"
)
DEFAULT_OUTPUT_DIR = "analysis/test_wrong_videos_unknown_v2_dense_a0p85_w0p85"
MODEL_NAME = "unknown_v2_dense_relaxed_only_a0p85_w0p85"
MAPS = [
    "original",
    "FoV invalid",
    "patch class",
    "patch conf",
    "validity",
    "eff. weight",
    "unknown",
]


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int = 20, fill=(25, 25, 25)) -> None:
    draw.multiline_text(xy, value, font=font(size), fill=fill, spacing=4)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def colorize(values: np.ndarray, color: str = "viridis", size: int = 224) -> Image.Image:
    import matplotlib.cm as cm

    array = values.reshape(16, 16).astype(np.float32)
    if array.max() > array.min():
        norm = (array - array.min()) / (array.max() - array.min())
    else:
        norm = np.zeros_like(array)
    rgba = cm.get_cmap(color)(norm)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def class_map(predictions: np.ndarray, labels: list[str], size: int = 224) -> Image.Image:
    import matplotlib.cm as cm

    cmap = cm.get_cmap("tab20")
    colors = (cmap(np.arange(max(20, len(labels))))[:, :3] * 255).astype(np.uint8)
    rgb = colors[predictions.reshape(16, 16) % len(colors)]
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def mask_overlay(image: Image.Image, mask: np.ndarray, size: int = 224) -> Image.Image:
    base = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR).convert("RGBA")
    patch = size // 16
    alpha = np.kron(mask.reshape(16, 16), np.ones((patch, patch), dtype=np.float32))
    overlay_array = np.zeros((size, size, 4), dtype=np.uint8)
    overlay_array[:, :, 0] = 255
    overlay_array[:, :, 3] = (alpha * 120).astype(np.uint8)
    overlay = Image.fromarray(overlay_array, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def make_tile(image: Image.Image, label: str, width: int = 224, height: int = 224) -> Image.Image:
    tile = Image.new("RGB", (width, height + 28), "white")
    draw = ImageDraw.Draw(tile)
    draw_text(draw, (5, 5), label, 14)
    resized = image.convert("RGB")
    resized.thumbnail((width, height), Image.Resampling.LANCZOS)
    tile.paste(resized, ((width - resized.width) // 2, 28 + (height - resized.height) // 2))
    return tile


def make_board(
    original: Image.Image,
    tiles: list[tuple[str, Image.Image]],
    output_path: Path,
    info_lines: list[str],
) -> None:
    tile_width, tile_height = 224, 224
    header_height = 128
    stats_width = 360
    width = tile_width * len(tiles) + stats_width
    height = header_height + tile_height + 28
    board = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(board)
    draw_text(draw, (18, 14), info_lines[0], 24)
    draw_text(draw, (18, 50), "\n".join(info_lines[1:]), 16, (70, 70, 70))
    x = 0
    for label, image in tiles:
        board.paste(make_tile(image, label, tile_width, tile_height), (x, header_height))
        x += tile_width
    draw.rectangle([x, header_height, width - 1, height - 1], fill=(248, 250, 252), outline=(220, 220, 220))
    draw_text(draw, (x + 14, header_height + 16), "Frame stats", 18)
    draw_text(draw, (x + 14, header_height + 48), "\n".join(info_lines[4:]), 15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=92)


def write_mp4(frame_paths: list[Path], output_path: Path, fps: int) -> None:
    import cv2

    if not frame_paths:
        raise ValueError("No frames were provided for video writing")
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise ValueError(f"Could not read first frame: {frame_paths[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output_path}")
    try:
        for path in frame_paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Could not read frame: {path}")
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()

def sample_by_video(test_json: str) -> dict[str, dict]:
    data = load_json(test_json)
    return {sample["video_ID"]: sample for sample in labeled_samples(data)}


def create_manifest(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    train_data = load_json(args.train_json)
    labels = train_data["label_list"]
    samples = sample_by_video(args.test_json)
    rows = []
    for row in read_csv(run_dir / "test_video_predictions.csv"):
        target = int(row["target"])
        prediction = int(row["prediction"])
        if target == prediction:
            continue
        video_id = row["video_id"]
        sample = samples[video_id]
        true_name = labels[target]
        pred_name = labels[prediction] if prediction < len(labels) else "unknown"
        rows.append(
            {
                "task_index": len(rows),
                "video_id": video_id,
                "true_index": target,
                "true_label": true_name,
                "pred_index": prediction,
                "pred_label": pred_name,
                "num_frames": len(sample["hq_img_paths"]),
                "target_probability": json.loads(row["probabilities"])[target],
                "prediction_confidence": max(json.loads(row["probabilities"])),
                "output_dir": str(output_dir / safe_name(true_name) / safe_name(video_id)),
            }
        )
    write_csv(output_dir / "manifest.csv", rows)
    print(json.dumps({"event": "manifest_done", "videos": len(rows), "path": str(output_dir / "manifest.csv")}))


def render_video(args: argparse.Namespace) -> None:
    output_root = Path(args.output_dir)
    manifest = read_csv(output_root / "manifest.csv")
    row = manifest[args.task_index]
    train_data = load_json(args.train_json)
    test_samples = sample_by_video(args.test_json)
    labels = train_data["label_list"]
    checkpoint = torch.load(Path(args.run_dir) / "best.pt", map_location="cpu", weights_only=False)
    checkpoint_labels = checkpoint.get("labels", labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.run_dir) / "best.pt", len(checkpoint_labels), device)
    transform = build_transform(False, 224)

    video_id = row["video_id"]
    sample = test_samples[video_id]
    target = int(row["true_index"])
    video_prediction = int(row["pred_index"])
    true_label = row["true_label"]
    pred_label = row["pred_label"]
    output_dir = Path(row["output_dir"])
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    include_bright = args.fov_mask_variant == "black_bright"
    per_frame_rows = []
    frame_paths = []
    print(json.dumps({"event": "video_start", "task_index": args.task_index, "video_id": video_id, "frames": len(sample["hq_img_paths"])}), flush=True)

    with torch.inference_mode():
        for frame_index, path in enumerate(sample["hq_img_paths"]):
            image = Image.open(path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            output = model(tensor)
            frame_probs = output.frame_log_probs.exp().squeeze(0).cpu().numpy()
            patch_probs = output.patch_logits.softmax(dim=-1).squeeze(0).cpu().numpy()
            patch_predictions = patch_probs.argmax(axis=1)
            patch_confidences = patch_probs.max(axis=1)
            weights = output.normalized_weights.squeeze(0).cpu().numpy()
            validity = output.validity.squeeze(0).cpu().numpy()
            unknown = patch_probs[:, -1]
            invalid_mask = fov_invalid_mask(image, include_bright=include_bright).cpu().numpy()
            frame_prediction = int(frame_probs.argmax())
            tiles = [
                ("original", image.resize((224, 224), Image.Resampling.BILINEAR)),
                ("FoV invalid", mask_overlay(image, invalid_mask)),
                ("patch class", class_map(patch_predictions, checkpoint_labels)),
                ("patch conf", colorize(patch_confidences, "viridis")),
                ("validity", colorize(validity, "magma")),
                ("eff. weight", colorize(weights, "viridis")),
                ("unknown", colorize(unknown, "plasma")),
            ]
            info_lines = [
                f"{MODEL_NAME} | {video_id} | frame {frame_index + 1}/{len(sample['hq_img_paths'])}",
                f"true: {true_label} | video pred: {pred_label} | frame pred: {checkpoint_labels[frame_prediction]}",
                f"video confidence: {float(row['prediction_confidence']):.3f} | frame pred conf: {frame_probs[frame_prediction]:.3f}",
                f"frame path: {path}",
                f"true prob: {frame_probs[target]:.3f}",
                f"video-pred prob: {frame_probs[video_prediction]:.3f}",
                f"unknown patch mean: {unknown.mean():.3f}",
                f"unknown low validity mean: {unknown[validity < 0.1].mean() if np.any(validity < 0.1) else float('nan'):.3f}",
                f"validity mean: {validity.mean():.3f}",
                f"eff weight max: {weights.max():.3f}",
                f"FoV invalid ratio: {invalid_mask.mean():.3f}",
            ]
            frame_output = frames_dir / f"frame_{frame_index:06d}.jpg"
            make_board(image, tiles, frame_output, info_lines)
            frame_paths.append(frame_output)
            per_frame_rows.append(
                {
                    "frame_index": frame_index,
                    "frame_path": path,
                    "board_path": str(frame_output),
                    "frame_prediction": frame_prediction,
                    "frame_prediction_label": checkpoint_labels[frame_prediction],
                    "frame_prediction_confidence": float(frame_probs[frame_prediction]),
                    "true_probability": float(frame_probs[target]),
                    "video_prediction_probability": float(frame_probs[video_prediction]),
                    "unknown_patch_mean": float(unknown.mean()),
                    "validity_mean": float(validity.mean()),
                    "effective_weight_max": float(weights.max()),
                    "fov_invalid_ratio": float(invalid_mask.mean()),
                }
            )
            if (frame_index + 1) % 50 == 0:
                print(json.dumps({"event": "video_progress", "video_id": video_id, "frame": frame_index + 1}), flush=True)

    write_csv(output_dir / "frame_manifest.csv", per_frame_rows)
    mp4_path = output_dir / f"{safe_name(video_id)}__true_{safe_name(true_label)}__pred_{safe_name(pred_label)}.mp4"
    write_mp4(frame_paths, mp4_path, args.fps)
    with open(output_dir / "video_summary.json", "w", encoding="utf-8") as handle:
        json.dump({**row, "mp4_path": str(mp4_path), "frames_dir": str(frames_dir)}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"event": "video_done", "task_index": args.task_index, "video_id": video_id, "mp4": str(mp4_path)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize every frame of wrong test videos for the dense unknown-v2 model.")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--fov-mask-variant", choices=["black_only", "black_bright"], default="black_bright")
    parser.add_argument("--fps", type=int, default=6)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("create-manifest")
    render = subparsers.add_parser("render-video")
    render.add_argument("--task-index", type=int, required=True)
    args = parser.parse_args()
    if args.command == "create-manifest":
        create_manifest(args)
    elif args.command == "render-video":
        render_video(args)


if __name__ == "__main__":
    main()
