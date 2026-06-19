from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PANELS = [
    ("original", "original.png"),
    ("black only", "fov_mask_black_only_overlay.png"),
    ("black + bright", "fov_mask_black_plus_bright_overlay.png"),
    ("patch grid", "patch_stats_grid.png"),
]


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int) -> None:
    draw.text(xy, value, font=font(size), fill=(25, 25, 25))


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a contact sheet for FoV mask probe outputs.")
    parser.add_argument("--probe-dir", default="analysis/fov_mask_probe")
    parser.add_argument("--output", default="analysis/fov_mask_probe/contact_sheet.jpg")
    parser.add_argument("--tile-size", type=int, default=150)
    args = parser.parse_args()

    probe_dir = Path(args.probe_dir)
    rows = read_rows(probe_dir / "summary.csv")
    left_width = 270
    header_height = 70
    row_height = args.tile_size + 56
    width = left_width + len(PANELS) * args.tile_size
    height = header_height + len(rows) * row_height
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    text(draw, (18, 16), "FoV mask probe", 32)
    text(draw, (18, 48), "Blue=black/dark invalid, red=bright invalid, green=valid in grid", 15)
    for col, (label, _) in enumerate(PANELS):
        text(draw, (left_width + col * args.tile_size + 8, 46), label, 14)
    for row_index, row in enumerate(rows):
        y = header_height + row_index * row_height
        draw.rectangle([0, y, width, y + row_height - 1], outline=(220, 220, 220))
        label = f"{row['class_name']} | {row['video_id']} | frame {row['frame_rank']}"
        ratios = (
            f"black {float(row['black_invalid_ratio']):.1%} | "
            f"bright {float(row['bright_invalid_ratio']):.1%} | "
            f"both {float(row['black_plus_bright_invalid_ratio']):.1%}"
        )
        text(draw, (18, y + 22), label, 18)
        text(draw, (18, y + 48), ratios, 14)
        frame_dir = Path(row["output_dir"])
        for col, (_, filename) in enumerate(PANELS):
            path = frame_dir / filename
            if path.exists():
                image = Image.open(path).convert("RGB").resize((args.tile_size, args.tile_size), Image.Resampling.LANCZOS)
            else:
                image = Image.new("RGB", (args.tile_size, args.tile_size), (240, 240, 240))
            sheet.paste(image, (left_width + col * args.tile_size, y + 4))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)
    print(output)


if __name__ == "__main__":
    main()
