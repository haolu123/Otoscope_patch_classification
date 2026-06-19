from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def label_index(sample: dict) -> int:
    return sample["labels"].index(1)


def labeled_samples(dataset: dict) -> list[dict]:
    return [sample for sample in dataset["samples"] if sum(sample["labels"]) == 1]


def samples_for_ids(dataset: dict, video_ids: list[str]) -> list[dict]:
    video_id_set = set(video_ids)
    return [sample for sample in labeled_samples(dataset) if sample["video_ID"] in video_id_set]


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_") else "_" for character in value)


def local_image_path(path: str) -> str:
    translations = {
        "/isilon/datalake/gurcan_rsch/": r"\\medctr.ad.wfubmc.edu\dfs\gurcan_rsch$\\",
        "/isilon/datalake/cialab/": r"\\medctr.ad.wfubmc.edu\dfs\cialab$\\",
    }
    normalized = path.replace("\\", "/")
    for hpc_prefix, local_prefix in translations.items():
        if normalized.startswith(hpc_prefix):
            return local_prefix + normalized[len(hpc_prefix) :].replace("/", "\\")
    return path


def resize_image(path: str, image_size: int) -> Image.Image:
    with Image.open(local_image_path(path)) as image:
        return image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)


def rgb_to_saturation(rgb: np.ndarray) -> np.ndarray:
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    saturation = np.zeros_like(maximum)
    mask = maximum > 1e-8
    saturation[mask] = (maximum[mask] - minimum[mask]) / maximum[mask]
    return saturation


def patch_statistics(
    image: Image.Image,
    grid_size: int,
    black_threshold: float,
    texture_threshold: float,
    bright_threshold: float,
    bright_texture_threshold: float,
) -> list[dict]:
    array = np.asarray(image, dtype=np.float32) / 255.0
    intensity = array.mean(axis=2)
    saturation = rgb_to_saturation(array)
    patch_size = image.width // grid_size
    rows = []
    for row in range(grid_size):
        for col in range(grid_size):
            y0, y1 = row * patch_size, (row + 1) * patch_size
            x0, x1 = col * patch_size, (col + 1) * patch_size
            patch_intensity = intensity[y0:y1, x0:x1]
            patch_saturation = saturation[y0:y1, x0:x1]
            mean_intensity = float(patch_intensity.mean())
            std_intensity = float(patch_intensity.std())
            mean_saturation = float(patch_saturation.mean())
            black_invalid = mean_intensity < black_threshold and std_intensity < texture_threshold
            bright_invalid = mean_intensity > bright_threshold and std_intensity < bright_texture_threshold
            rows.append(
                {
                    "patch_index": row * grid_size + col,
                    "patch_row": row,
                    "patch_col": col,
                    "mean_intensity": mean_intensity,
                    "std_intensity": std_intensity,
                    "mean_saturation": mean_saturation,
                    "black_invalid": black_invalid,
                    "bright_invalid": bright_invalid,
                    "black_only_invalid": black_invalid,
                    "black_plus_bright_invalid": black_invalid or bright_invalid,
                }
            )
    return rows


def draw_overlay(image: Image.Image, stats: list[dict], grid_size: int, include_bright: bool, output_path: Path) -> None:
    patch_size = image.width // grid_size
    overlay = image.convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    for row in stats:
        x0 = int(row["patch_col"]) * patch_size
        y0 = int(row["patch_row"]) * patch_size
        x1 = x0 + patch_size
        y1 = y0 + patch_size
        black = bool(row["black_invalid"])
        bright = bool(row["bright_invalid"]) if include_bright else False
        if black and bright:
            fill = (170, 60, 210, 120)
        elif black:
            fill = (30, 90, 230, 120)
        elif bright:
            fill = (235, 75, 35, 120)
        else:
            fill = None
        if fill is not None:
            draw.rectangle([x0, y0, x1, y1], fill=fill)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255, 90), width=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(output_path)


def draw_grid(stats: list[dict], grid_size: int, output_path: Path, cell_size: int = 28) -> None:
    image = Image.new("RGB", (grid_size * cell_size, grid_size * cell_size), "white")
    draw = ImageDraw.Draw(image)
    colors = {
        "valid": (70, 180, 100),
        "black": (30, 90, 230),
        "bright": (235, 75, 35),
        "both": (170, 60, 210),
    }
    for row in stats:
        black = bool(row["black_invalid"])
        bright = bool(row["bright_invalid"])
        if black and bright:
            color = colors["both"]
        elif black:
            color = colors["black"]
        elif bright:
            color = colors["bright"]
        else:
            color = colors["valid"]
        x0 = int(row["patch_col"]) * cell_size
        y0 = int(row["patch_row"]) * cell_size
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=color, outline=(255, 255, 255))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_samples_by_class(samples: list[dict], labels: list[str], num_videos: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    grouped: dict[int, list[dict]] = {index: [] for index in range(len(labels))}
    for sample in samples:
        grouped[label_index(sample)].append(sample)
    selected = []
    used = set()
    for class_index in range(len(labels)):
        candidates = grouped[class_index]
        if not candidates:
            continue
        sample = rng.choice(candidates)
        selected.append(sample)
        used.add(sample["video_ID"])
    remaining = [sample for sample in samples if sample["video_ID"] not in used]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, num_videos - len(selected))])
    return selected[:num_videos]


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe image-derived FoV masks on sampled otoscope frames.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--output-dir", default="analysis/fov_mask_probe")
    parser.add_argument("--num-videos", type=int, default=10)
    parser.add_argument("--frames-per-video", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--black-threshold", type=float, default=0.08)
    parser.add_argument("--texture-threshold", type=float, default=0.05)
    parser.add_argument("--bright-threshold", type=float, default=0.92)
    parser.add_argument("--bright-texture-threshold", type=float, default=0.04)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    data = load_json(args.train_json)
    split = load_json(args.split_json)
    labels = data["label_list"]
    samples = samples_for_ids(data, split["validation_video_ids"])
    selected_samples = select_samples_by_class(samples, labels, args.num_videos, args.seed)
    selected_frame_rows = []
    summary_rows = []

    for sample in selected_samples:
        class_name = labels[label_index(sample)]
        frame_paths = sample["hq_img_paths"]
        selected_paths = rng.sample(frame_paths, min(args.frames_per_video, len(frame_paths)))
        for frame_rank, frame_path in enumerate(selected_paths, start=1):
            image = resize_image(frame_path, args.image_size)
            stats = patch_statistics(
                image,
                args.grid_size,
                args.black_threshold,
                args.texture_threshold,
                args.bright_threshold,
                args.bright_texture_threshold,
            )
            frame_stem = Path(frame_path).stem
            frame_dir = output_dir / safe_name(class_name) / safe_name(sample["video_ID"]) / f"{frame_rank:02d}_{frame_stem}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            image.save(frame_dir / "original.png")
            draw_overlay(image, stats, args.grid_size, False, frame_dir / "fov_mask_black_only_overlay.png")
            draw_overlay(image, stats, args.grid_size, True, frame_dir / "fov_mask_black_plus_bright_overlay.png")
            draw_grid(stats, args.grid_size, frame_dir / "patch_stats_grid.png")
            patch_rows = [
                {
                    "video_id": sample["video_ID"],
                    "frame_path": frame_path,
                    "class_name": class_name,
                    **row,
                }
                for row in stats
            ]
            write_csv(frame_dir / "patch_stats.csv", patch_rows)
            black_ratio = sum(row["black_invalid"] for row in stats) / len(stats)
            bright_ratio = sum(row["bright_invalid"] for row in stats) / len(stats)
            black_plus_bright_ratio = sum(row["black_plus_bright_invalid"] for row in stats) / len(stats)
            record = {
                "video_id": sample["video_ID"],
                "class_name": class_name,
                "frame_path": frame_path,
                "frame_rank": frame_rank,
                "black_invalid_ratio": black_ratio,
                "bright_invalid_ratio": bright_ratio,
                "black_plus_bright_invalid_ratio": black_plus_bright_ratio,
                "output_dir": str(frame_dir),
            }
            selected_frame_rows.append(record)
            summary_rows.append(record)

    write_csv(output_dir / "selected_frames.csv", selected_frame_rows)
    write_csv(output_dir / "summary.csv", summary_rows)
    print(output_dir)
    print(f"videos={len(selected_samples)} frames={len(selected_frame_rows)}")


if __name__ == "__main__":
    main()
