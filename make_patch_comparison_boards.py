from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MODELS = ["patch_uniform", "patch_validity", "stage2_binary_smooth"]
MAPS = [
    ("original", "original.png"),
    ("class", "patch_predicted_class_map.png"),
    ("confidence", "patch_confidence_heatmap.png"),
    ("weight", "effective_weight_heatmap.png"),
    ("validity", "validity_heatmap.png"),
]
FRAME_TYPES = ["most_confident", "average_confident", "least_confident"]


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_") else "_" for character in value)


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int = 24, fill=(25, 25, 25)) -> None:
    draw.text(xy, value, font=font(size), fill=fill)


def load_tile(path: Path, size: int, label: str) -> Image.Image:
    if path.exists():
        image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    else:
        image = Image.new("RGB", (size, size), (242, 242, 242))
        draw = ImageDraw.Draw(image)
        text(draw, (size // 2 - 30, size // 2 - 12), "N/A", 24, (120, 120, 120))
    canvas = Image.new("RGB", (size, size + 28), "white")
    canvas.paste(image, (0, 28))
    draw = ImageDraw.Draw(canvas)
    text(draw, (4, 2), label, 16)
    return canvas


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_index(report_root: Path) -> dict[tuple[str, str, str, str, str], dict]:
    selected_frames = read_rows(report_root / "summary" / "selected_frames.csv")
    selected_videos = read_rows(report_root / "summary" / "selected_videos.csv")
    ranks = {
        (row["model"], row["video_id"], row["selection_outcome"]): row["selection_rank"]
        for row in selected_videos
    }
    index = {}
    for row in selected_frames:
        rank = ranks.get((row["model"], row["video_id"], row["outcome"]))
        if rank is None:
            continue
        index[(row["model"], row["class_name"], row["outcome"], row["frame_type"], rank)] = row
    return index


def make_board(
    report_root: Path,
    output_path: Path,
    index: dict[tuple[str, str, str, str, str], dict],
    class_name: str,
    outcome: str,
    frame_type: str,
    tile_size: int,
) -> bool:
    ranks = ["1", "2", "3"]
    model_width = len(MAPS) * tile_size
    left_width = 150
    header_height = 116
    row_height = tile_size + 92
    width = left_width + len(MODELS) * model_width
    height = header_height + len(ranks) * row_height
    board = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(board)
    text(draw, (20, 16), f"{class_name} | {outcome} | {frame_type}", 34)
    text(draw, (20, 62), "Rows are selection ranks. Each model shows its own selected video/frame for this class.", 18)
    for model_index, model in enumerate(MODELS):
        x = left_width + model_index * model_width
        draw.rectangle([x, 88, x + model_width - 1, 115], fill=(235, 239, 245))
        text(draw, (x + 8, 91), model, 18)
    found_any = False
    for rank_index, rank in enumerate(ranks):
        y = header_height + rank_index * row_height
        draw.rectangle([0, y, width, y + row_height - 1], outline=(220, 220, 220))
        text(draw, (20, y + 20), f"Rank {rank}", 24)
        for model_index, model in enumerate(MODELS):
            x = left_width + model_index * model_width
            row = index.get((model, class_name, outcome, frame_type, rank))
            if row is None:
                text(draw, (x + 10, y + 42), "No selected frame", 18, (150, 70, 70))
                continue
            found_any = True
            video_note = (
                f"{row['video_id']} | true {row['true_class']} | video {row['video_prediction']} | "
                f"frame {row['frame_prediction']}"
            )
            confidence_note = (
                f"video conf {float(row['video_prediction_confidence']):.3f} | "
                f"frame conf {float(row['frame_confidence_for_video_prediction']):.3f}"
            )
            text(draw, (x + 6, y + 8), video_note[:86], 14)
            text(draw, (x + 6, y + 30), confidence_note, 14)
            report_dir = Path(row["report_dir"])
            if not report_dir.exists():
                report_dir = report_root / row["report_dir"]
            for map_index, (label, filename) in enumerate(MAPS):
                tile = load_tile(report_dir / filename, tile_size, label)
                board.paste(tile, (x + map_index * tile_size, y + 58))
    if not found_any:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=92)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build comparison contact sheets for patch representative outputs.")
    parser.add_argument("--report-root", default="analysis/selected_video_patch_reports")
    parser.add_argument("--output-dir", default="analysis/selected_video_patch_reports/comparison_boards")
    parser.add_argument("--tile-size", type=int, default=170)
    args = parser.parse_args()
    report_root = Path(args.report_root)
    output_dir = Path(args.output_dir)
    index = build_index(report_root)
    classes = sorted({key[1] for key in index})
    manifest = []
    for class_name in classes:
        for outcome in ("correct", "wrong"):
            for frame_type in FRAME_TYPES:
                filename = f"{safe_name(class_name)}__{outcome}__{frame_type}.jpg"
                output_path = output_dir / filename
                if make_board(report_root, output_path, index, class_name, outcome, frame_type, args.tile_size):
                    manifest.append(
                        {
                            "class_name": class_name,
                            "outcome": outcome,
                            "frame_type": frame_type,
                            "path": str(output_path),
                        }
                    )
    with open(output_dir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_name", "outcome", "frame_type", "path"])
        writer.writeheader()
        writer.writerows(manifest)
    print(output_dir)
    print(f"boards={len(manifest)}")


if __name__ == "__main__":
    main()
