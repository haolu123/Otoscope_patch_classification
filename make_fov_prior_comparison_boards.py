from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MODELS = [
    "black_only_0.05",
    "black_only_0.1",
    "black_only_0.2",
    "black_bright_0.05",
    "black_bright_0.1",
    "black_bright_0.2",
]
MAPS = [
    ("original", "original.png"),
    ("FoV invalid", "fov_invalid_overlay.png"),
    ("class", "patch_predicted_class_map.png"),
    ("patch conf", "patch_confidence_heatmap.png"),
    ("validity", "validity_heatmap.png"),
    ("eff. weight", "effective_weight_heatmap.png"),
]
FRAME_TYPES = ["most_confident", "average_confident", "least_confident"]


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_", ".") else "_" for character in value)


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int = 24, fill=(25, 25, 25)) -> None:
    draw.text(xy, value, font=font(size), fill=fill)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_tile(path: Path, width: int, height: int, label: str) -> Image.Image:
    if path.exists():
        image = Image.open(path).convert("RGB")
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (width, height + 24), "white")
        tile.paste(image, ((width - image.width) // 2, 24 + (height - image.height) // 2))
    else:
        tile = Image.new("RGB", (width, height + 24), (242, 242, 242))
        draw = ImageDraw.Draw(tile)
        text(draw, (width // 2 - 18, height // 2), "N/A", 18, (120, 120, 120))
    draw = ImageDraw.Draw(tile)
    text(draw, (4, 3), label, 13)
    return tile


def build_index(report_root: Path) -> dict[tuple[str, str, str, str, str], dict]:
    rows = read_rows(report_root / "summary" / "frame_model_summaries.csv")
    index = {}
    for row in rows:
        key = (
            row["model"],
            row["selection_class_name"],
            row["selection_outcome"],
            row["selection_rank"],
            row["frame_type"],
        )
        index[key] = row
    return index


def stat_lines(row: dict) -> list[str]:
    return [
        f"pred: {row['frame_prediction']}",
        f"conf: {float(row['frame_prediction_confidence']):.3f}",
        f"val invalid: {float(row['validity_on_invalid']):.3f}",
        f"val valid: {float(row['validity_on_valid']):.3f}",
        f"w invalid: {float(row['effective_weight_on_invalid']):.3f}",
        f"w valid: {float(row['effective_weight_on_valid']):.3f}",
    ]


def make_board(
    report_root: Path,
    output_path: Path,
    index: dict[tuple[str, str, str, str, str], dict],
    class_name: str,
    outcome: str,
    frame_type: str,
    rank: str,
    tile_width: int,
    tile_height: int,
) -> bool:
    rows = [index.get((model, class_name, outcome, rank, frame_type)) for model in MODELS]
    if not any(rows):
        return False
    left_width = 240
    stats_width = 170
    header_height = 118
    row_height = tile_height + 58
    map_width = len(MAPS) * tile_width
    width = left_width + map_width + stats_width
    height = header_height + len(MODELS) * row_height
    board = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(board)
    text(draw, (22, 16), f"{class_name} | {outcome} | rank {rank} | {frame_type}", 32)
    subtitle = "Rows compare the same anchor frame selected by black_bright_0.2. Red overlay marks invalid FoV patches."
    text(draw, (24, 58), subtitle, 17, (90, 90, 90))
    draw.rectangle([left_width, 88, left_width + map_width - 1, 114], fill=(235, 239, 245))
    for map_index, (label, _) in enumerate(MAPS):
        text(draw, (left_width + map_index * tile_width + 8, 92), label, 15)
    text(draw, (left_width + map_width + 10, 92), "Frame stats", 15)
    for model_index, model in enumerate(MODELS):
        y = header_height + model_index * row_height
        draw.rectangle([0, y, width, y + row_height - 1], outline=(220, 220, 220))
        fill = (248, 250, 252) if model_index % 2 == 0 else (255, 255, 255)
        draw.rectangle([0, y, width, y + row_height - 1], fill=fill)
        draw.line([0, y, width, y], fill=(220, 220, 220), width=1)
        text(draw, (18, y + 20), model, 20)
        text(draw, (18, y + 50), "best" if model == "black_bright_0.2" else "", 14, (15, 118, 110))
        row = index.get((model, class_name, outcome, rank, frame_type))
        if row is None:
            text(draw, (left_width + 12, y + 44), "No frame summary", 18, (150, 70, 70))
            continue
        report_dir = Path(row["report_dir"])
        if not report_dir.exists():
            report_dir = report_root / row["report_dir"]
        for map_index, (label, filename) in enumerate(MAPS):
            tile = load_tile(report_dir / filename, tile_width, tile_height, label)
            board.paste(tile, (left_width + map_index * tile_width, y + 8))
        sx = left_width + map_width + 10
        for line_index, line in enumerate(stat_lines(row)):
            text(draw, (sx, y + 14 + line_index * 22), line, 14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=92)
    return True


def make_contact_sheet(paths: list[Path], output_path: Path, thumb_width: int = 420) -> None:
    if not paths:
        return
    thumbs = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        height = max(1, round(image.height * thumb_width / image.width))
        thumbs.append(image.resize((thumb_width, height), Image.Resampling.LANCZOS))
    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    margin = 18
    label_height = 26
    cell_height = max(thumb.height for thumb in thumbs) + label_height
    sheet = Image.new("RGB", (cols * thumb_width + (cols + 1) * margin, rows * cell_height + (rows + 1) * margin), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (path, thumb) in enumerate(zip(paths, thumbs)):
        row, col = divmod(index, cols)
        x = margin + col * (thumb_width + margin)
        y = margin + row * (cell_height + margin)
        text(draw, (x, y), path.stem[:70], 14)
        sheet.paste(thumb, (x, y + label_height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build comparison boards for FoV-prior patch models.")
    parser.add_argument("--report-root", default="analysis/fov_prior_reports")
    parser.add_argument("--output-dir", default="analysis/fov_prior_reports/comparison_boards")
    parser.add_argument("--tile-width", type=int, default=150)
    parser.add_argument("--tile-height", type=int, default=120)
    args = parser.parse_args()
    report_root = Path(args.report_root)
    output_dir = Path(args.output_dir)
    index = build_index(report_root)
    classes = sorted({key[1] for key in index})
    manifest = []
    for class_name in classes:
        for outcome in ("correct", "wrong"):
            for rank in ("1", "2", "3"):
                for frame_type in FRAME_TYPES:
                    filename = f"{safe_name(class_name)}__{outcome}__rank{rank}__{frame_type}.jpg"
                    output_path = output_dir / filename
                    if make_board(
                        report_root,
                        output_path,
                        index,
                        class_name,
                        outcome,
                        frame_type,
                        rank,
                        args.tile_width,
                        args.tile_height,
                    ):
                        manifest.append(
                            {
                                "class_name": class_name,
                                "outcome": outcome,
                                "rank": rank,
                                "frame_type": frame_type,
                                "path": str(output_path),
                            }
                        )
    write_path = output_dir / "manifest.csv"
    write_path.parent.mkdir(parents=True, exist_ok=True)
    with open(write_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_name", "outcome", "rank", "frame_type", "path"])
        writer.writeheader()
        writer.writerows(manifest)
    board_paths = [Path(row["path"]) for row in manifest]
    make_contact_sheet(board_paths, output_dir / "contact_sheet_all.jpg")
    make_contact_sheet([path for path in board_paths if "__correct__" in path.name], output_dir / "contact_sheet_correct.jpg")
    make_contact_sheet([path for path in board_paths if "__wrong__" in path.name], output_dir / "contact_sheet_wrong.jpg")
    print(output_dir)
    print(f"boards={len(manifest)}")


if __name__ == "__main__":
    main()
