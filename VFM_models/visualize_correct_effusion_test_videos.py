from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_fov_prior_representatives import load_model, safe_name
from otoscope_vfm.data import build_transform, fov_invalid_mask, labeled_samples, load_json
from visualize_wrong_test_videos import (
    DEFAULT_RUN_DIR,
    MODEL_NAME,
    colorize,
    draw_text,
    mask_overlay,
    read_csv,
    sample_by_video,
    write_csv,
    write_mp4,
)


DEFAULT_OUTPUT_DIR = "analysis/test_correct_effusion_videos_unknown_v2_dense_a0p85_w0p85"

def tab20_color(index: int, labels: list[str]) -> tuple[int, int, int]:
    import matplotlib.cm as cm

    cmap = cm.get_cmap("tab20")
    colors = (cmap(np.arange(max(20, len(labels))))[:, :3] * 255).astype(np.uint8)
    color = colors[index % len(colors)]
    return int(color[0]), int(color[1]), int(color[2])


def class_map(predictions: np.ndarray, labels: list[str], size: int = 224) -> Image.Image:
    import matplotlib.cm as cm

    cmap = cm.get_cmap("tab20")
    colors = (cmap(np.arange(max(20, len(labels))))[:, :3] * 255).astype(np.uint8)
    rgb = colors[predictions.reshape(16, 16) % len(colors)]
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def make_tile(image: Image.Image, label: str, width: int = 224, height: int = 224) -> Image.Image:
    tile = Image.new("RGB", (width, height + 28), "white")
    draw = ImageDraw.Draw(tile)
    draw_text(draw, (5, 5), label, 14)
    resized = image.convert("RGB")
    resized.thumbnail((width, height), Image.Resampling.LANCZOS)
    tile.paste(resized, ((width - resized.width) // 2, 28 + (height - resized.height) // 2))
    return tile


def draw_swatch(draw: ImageDraw.ImageDraw, xy: tuple[int, int], color: tuple[int, int, int], label: str) -> int:
    x, y = xy
    draw.rectangle([x, y, x + 20, y + 20], fill=color, outline=(60, 60, 60))
    draw_text(draw, (x + 30, y + 1), label, 14)
    return y + 28


def draw_heatmap_legend(draw: ImageDraw.ImageDraw, xy: tuple[int, int], width: int = 150, height: int = 16) -> int:
    x, y = xy
    gradient = np.linspace(0.0, 1.0, width, dtype=np.float32)
    image = colorize(np.tile(gradient, 16), "viridis", size=width).resize((width, height), Image.Resampling.BILINEAR)
    return_image = image.convert("RGB")
    # ImageDraw cannot paste directly; caller owns the board image, so this is handled in make_board.
    return y + height + 24



def heatmap_gradient(cmap_name: str, width: int = 190, height: int = 18) -> Image.Image:
    import matplotlib.cm as cm

    values = np.linspace(0.0, 1.0, width, dtype=np.float32)
    rgb = (cm.get_cmap(cmap_name)(values)[None, :, :3] * 255).astype(np.uint8)
    rgb = np.repeat(rgb, height, axis=0)
    return Image.fromarray(rgb, mode="RGB")

def make_board(
    tiles: list[tuple[str, Image.Image]],
    output_path: Path,
    info_lines: list[str],
    labels: list[str],
) -> None:
    tile_width, tile_height = 224, 224
    header_height = 138
    stats_width = 330
    legend_width = 390
    width = tile_width * len(tiles) + stats_width + legend_width
    height = header_height + tile_height + 28
    board = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(board)

    draw_text(draw, (18, 14), info_lines[0], 24)
    draw_text(draw, (18, 52), "\n".join(info_lines[1:4]), 16, (70, 70, 70))

    x = 0
    for label, image in tiles:
        board.paste(make_tile(image, label, tile_width, tile_height), (x, header_height))
        x += tile_width

    draw.rectangle([x, header_height, x + stats_width - 1, height - 1], fill=(248, 250, 252), outline=(220, 220, 220))
    draw_text(draw, (x + 14, header_height + 16), "Frame stats", 18)
    draw_text(draw, (x + 14, header_height + 48), "\n".join(info_lines[4:]), 15)

    lx = x + stats_width
    draw.rectangle([lx, header_height, width - 1, height - 1], fill=(255, 255, 255), outline=(220, 220, 220))
    y = header_height + 12
    draw_text(draw, (lx + 14, y), "Legend", 20)
    y += 34
    draw_text(draw, (lx + 14, y), "FoV invalid", 15, (60, 60, 60))
    y += 24
    y = draw_swatch(draw, (lx + 18, y), (255, 0, 0), "background / overexposed")
    y += 10
    draw_text(draw, (lx + 14, y), "Patch class", 15, (60, 60, 60))
    y += 24
    for label in ("unknown", "normal", "effusion", "retraction"):
        y = draw_swatch(draw, (lx + 18, y), tab20_color(labels.index(label), labels), label)
    y += 10
    draw_text(draw, (lx + 14, y), "Heatmap panels", 15, (60, 60, 60))
    y += 24
    for legend_label, cmap_name in (
        ("patch conf / eff. weight", "viridis"),
        ("validity", "magma"),
        ("unknown", "plasma"),
    ):
        draw_text(draw, (lx + 18, y), legend_label, 13, (70, 70, 70))
        y += 18
        gradient_image = heatmap_gradient(cmap_name, 190, 16)
        board.paste(gradient_image, (lx + 18, y))
        draw.rectangle([lx + 18, y, lx + 207, y + 15], outline=(60, 60, 60))
        draw_text(draw, (lx + 214, y - 1), "larger", 13, (70, 70, 70))
        y += 24

    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=92)


def create_manifest(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    train_data = load_json(args.train_json)
    labels = train_data["label_list"]
    effusion_index = labels.index("effusion")
    samples = sample_by_video(args.test_json)
    selected = []
    for row in read_csv(run_dir / "test_video_predictions.csv"):
        target = int(row["target"])
        prediction = int(row["prediction"])
        if target != effusion_index or prediction != effusion_index:
            continue
        probabilities = json.loads(row["probabilities"])
        video_id = row["video_id"]
        selected.append(
            {
                "video_id": video_id,
                "true_index": target,
                "true_label": "effusion",
                "pred_index": prediction,
                "pred_label": "effusion",
                "num_frames": len(samples[video_id]["hq_img_paths"]),
                "effusion_probability": probabilities[effusion_index],
                "prediction_confidence": probabilities[prediction],
            }
        )
    selected.sort(key=lambda row: float(row["prediction_confidence"]), reverse=True)
    rows = []
    for row in selected[: args.limit]:
        rows.append(
            {
                "task_index": len(rows),
                **row,
                "output_dir": str(output_dir / "effusion" / safe_name(row["video_id"])),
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
                f"{MODEL_NAME} | correct effusion | {video_id} | frame {frame_index + 1}/{len(sample['hq_img_paths'])}",
                "true: effusion | video pred: effusion",
                f"video effusion prob: {float(row['effusion_probability']):.3f} | frame pred: {checkpoint_labels[frame_prediction]}",
                f"frame path: {path}",
                f"frame effusion prob: {frame_probs[target]:.3f}",
                f"frame pred conf: {frame_probs[frame_prediction]:.3f}",
                f"unknown patch mean: {unknown.mean():.3f}",
                f"validity mean: {validity.mean():.3f}",
                f"eff weight max: {weights.max():.3f}",
                f"FoV invalid ratio: {invalid_mask.mean():.3f}",
            ]
            frame_output = frames_dir / f"frame_{frame_index:06d}.jpg"
            make_board(tiles, frame_output, info_lines, checkpoint_labels)
            frame_paths.append(frame_output)
            per_frame_rows.append(
                {
                    "frame_index": frame_index,
                    "frame_path": path,
                    "board_path": str(frame_output),
                    "frame_prediction": frame_prediction,
                    "frame_prediction_label": checkpoint_labels[frame_prediction],
                    "frame_prediction_confidence": float(frame_probs[frame_prediction]),
                    "effusion_probability": float(frame_probs[target]),
                    "unknown_patch_mean": float(unknown.mean()),
                    "validity_mean": float(validity.mean()),
                    "effective_weight_max": float(weights.max()),
                    "fov_invalid_ratio": float(invalid_mask.mean()),
                }
            )
            if (frame_index + 1) % 50 == 0:
                print(json.dumps({"event": "video_progress", "video_id": video_id, "frame": frame_index + 1}), flush=True)

    write_csv(output_dir / "frame_manifest.csv", per_frame_rows)
    mp4_path = output_dir / f"{safe_name(video_id)}__true_effusion__pred_effusion__legend.mp4"
    write_mp4(frame_paths, mp4_path, args.fps)
    with open(output_dir / "video_summary.json", "w", encoding="utf-8") as handle:
        json.dump({**row, "mp4_path": str(mp4_path), "frames_dir": str(frames_dir)}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"event": "video_done", "task_index": args.task_index, "video_id": video_id, "mp4": str(mp4_path)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize correct effusion test videos with an explicit legend.")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--fov-mask-variant", choices=["black_only", "black_bright"], default="black_bright")
    parser.add_argument("--fps", type=int, default=6)
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest = subparsers.add_parser("create-manifest")
    manifest.add_argument("--limit", type=int, default=10)
    render = subparsers.add_parser("render-video")
    render.add_argument("--task-index", type=int, required=True)
    args = parser.parse_args()
    if args.command == "create-manifest":
        create_manifest(args)
    elif args.command == "render-video":
        render_video(args)


if __name__ == "__main__":
    main()
