from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path("analysis/model_architecture_patch_c_fov_coverage.jpg")
W, H = 2400, 1350


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT_TITLE = load_font(44, True)
FONT_H = load_font(30, True)
FONT = load_font(24)
FONT_SMALL = load_font(20)
FONT_TINY = load_font(18)


COLORS = {
    "bg": (248, 250, 252),
    "box": (255, 255, 255),
    "network": (218, 235, 255),
    "head": (255, 235, 204),
    "output": (220, 246, 226),
    "loss": (255, 224, 224),
    "mask": (255, 213, 213),
    "border": (65, 80, 100),
    "arrow": (45, 55, 72),
    "muted": (88, 98, 112),
    "blue": (42, 104, 176),
    "orange": (188, 105, 24),
    "green": (40, 135, 78),
    "red": (190, 60, 60),
}


def wrapped_lines(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, width=width) if part else [""])
    return lines


def box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    body: str = "",
    fill: tuple[int, int, int] | None = None,
    border: tuple[int, int, int] | None = None,
    title_color: tuple[int, int, int] = (20, 30, 45),
    body_width: int = 28,
) -> None:
    fill = fill or COLORS["box"]
    border = border or COLORS["border"]
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=22, fill=fill, outline=border, width=3)
    draw.text((x0 + 24, y0 + 18), title, font=FONT_H, fill=title_color)
    if body:
        y = y0 + 62
        for line in wrapped_lines(body, body_width):
            draw.text((x0 + 24, y), line, font=FONT_SMALL, fill=(34, 44, 60))
            y += 25


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, font=FONT, fill=(30, 40, 55)) -> None:
    draw.multiline_text(xy, value, font=font, fill=fill, spacing=6)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int] = COLORS["arrow"],
    width: int = 4,
) -> None:
    draw.line([start, end], fill=color, width=width)
    x0, y0 = start
    x1, y1 = end
    dx, dy = x1 - x0, y1 - y0
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    size = 16
    points = [
        (x1, y1),
        (x1 - ux * size + px * size * 0.55, y1 - uy * size + py * size * 0.55),
        (x1 - ux * size - px * size * 0.55, y1 - uy * size - py * size * 0.55),
    ]
    draw.polygon(points, fill=color)


def draw_patch_grid(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=18, fill=(235, 240, 246), outline=COLORS["border"], width=3)
    pad = 20
    gx0, gy0 = x0 + pad, y0 + 54
    size = min(x1 - x0 - 2 * pad, y1 - y0 - 74)
    cell = size / 16
    for r in range(16):
        for c in range(16):
            fill = (210, 226, 245) if (r + c) % 2 == 0 else (226, 238, 250)
            draw.rectangle(
                [gx0 + c * cell, gy0 + r * cell, gx0 + (c + 1) * cell - 1, gy0 + (r + 1) * cell - 1],
                fill=fill,
                outline=(180, 195, 215),
            )
    draw.text((x0 + 24, y0 + 18), "16 x 16 patch tokens", font=FONT_H, fill=(20, 30, 45))
    draw.text((x0 + 24, y1 - 42), "256 patches, token dim 768", font=FONT_SMALL, fill=COLORS["muted"])


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (W, H), COLORS["bg"])
    draw = ImageDraw.Draw(image)

    text(draw, (70, 42), "Patch C + FoV Prior + FoV-Valid Min Coverage", FONT_TITLE, (15, 25, 40))
    text(
        draw,
        (70, 96),
        "DINOv2 ViT-B/14 otoscope video classification model, no CLS auxiliary head, no unknown class",
        FONT,
        COLORS["muted"],
    )

    input_box = (70, 210, 350, 390)
    backbone_box = (470, 180, 890, 430)
    patch_box = (1020, 170, 1330, 480)
    class_box = (1490, 180, 1860, 360)
    valid_branch_box = (1490, 510, 1860, 690)
    pos_box = (1490, 820, 1860, 970)
    agg_box = (1990, 430, 2320, 690)
    video_box = (1990, 820, 2320, 980)
    fov_box = (70, 770, 420, 980)
    loss_box = (600, 850, 1260, 1140)
    train_box = (470, 500, 890, 670)

    box(draw, input_box, "Input Frame", "224 x 224\notoscope frame", COLORS["output"], COLORS["green"], COLORS["green"], 18)
    box(
        draw,
        backbone_box,
        "DINOv2 ViT-B/14",
        "Transformer backbone\npatch size 14\noutputs final patch tokens",
        COLORS["network"],
        COLORS["blue"],
        COLORS["blue"],
        28,
    )
    draw_patch_grid(draw, patch_box)
    box(
        draw,
        train_box,
        "Train / Freeze",
        "Frozen: patch embed, CLS/pos embed, blocks 1-8\nTrainable: blocks 9-12, final LayerNorm, heads, position weights",
        (236, 244, 255),
        COLORS["blue"],
        COLORS["blue"],
        46,
    )
    box(
        draw,
        class_box,
        "Patch Classification",
        "Shared MLP head on final patch tokens\nsoftmax over 7 classes\np_i",
        COLORS["head"],
        COLORS["orange"],
        COLORS["orange"],
        34,
    )
    box(
        draw,
        valid_branch_box,
        "Validity Gate",
        "LN(block 8 patch tokens) + LN(final patch tokens)\nMLP + sigmoid\nv_i in [0, 1]",
        COLORS["head"],
        COLORS["orange"],
        COLORS["orange"],
        36,
    )
    box(
        draw,
        pos_box,
        "Spatial Weights",
        "One trainable scalar per patch position\nsoftmax over 256 positions\ns_i",
        COLORS["head"],
        COLORS["orange"],
        COLORS["orange"],
        36,
    )
    box(
        draw,
        agg_box,
        "Patch Aggregation",
        "effective_i = s_i x v_i\nw_i = effective_i / sum_j effective_j\nframe_prob = sum_i w_i p_i",
        COLORS["output"],
        COLORS["green"],
        COLORS["green"],
        34,
    )
    box(draw, video_box, "Video Prediction", "Average frame probabilities\nover all frames in the video", COLORS["output"], COLORS["green"], COLORS["green"], 30)
    box(
        draw,
        fov_box,
        "FoV Mask Prior",
        "Black / bright low-texture patch detector\nproduces 16 x 16 invalid mask",
        COLORS["mask"],
        COLORS["red"],
        COLORS["red"],
        34,
    )
    box(
        draw,
        loss_box,
        "Training Losses",
        "L_total = L_frame + 0.05 L_binary + 0.01 L_smooth + 0.001 L_position + 0.20 L_fov + 0.20 L_fov_min_coverage\n\nL_frame: 7-class frame NLL\nL_fov: penalize validity on FoV-invalid patches\nL_fov_min_coverage: encourage >= 20% coverage within FoV-valid patches",
        COLORS["loss"],
        COLORS["red"],
        COLORS["red"],
        74,
    )

    arrow(draw, (350, 300), (470, 300))
    arrow(draw, (890, 300), (1020, 300))
    arrow(draw, (1330, 285), (1490, 270))
    arrow(draw, (1330, 380), (1490, 590))
    arrow(draw, (1860, 270), (1990, 500))
    arrow(draw, (1860, 600), (1990, 560))
    arrow(draw, (1860, 895), (1990, 620))
    arrow(draw, (2155, 690), (2155, 820))
    arrow(draw, (245, 390), (245, 770), COLORS["red"])
    arrow(draw, (420, 880), (600, 970), COLORS["red"])
    arrow(draw, (1675, 690), (1260, 960), COLORS["red"])
    arrow(draw, (1675, 970), (1260, 1040), COLORS["red"])
    arrow(draw, (2155, 690), (1260, 900), COLORS["red"])

    text(draw, (1010, 520), "Two branches from DINOv2:", FONT_H, (20, 30, 45))
    text(draw, (1040, 565), "1. Final patch tokens -> patch class probabilities", FONT, COLORS["muted"])
    text(draw, (1040, 605), "2. Block 8 + final residual tokens -> validity gate", FONT, COLORS["muted"])

    legend_y = 1190
    legend = [
        ("Neural backbone", COLORS["network"], COLORS["blue"]),
        ("Trainable heads / parameters", COLORS["head"], COLORS["orange"]),
        ("Probabilities / outputs", COLORS["output"], COLORS["green"]),
        ("FoV mask / losses", COLORS["loss"], COLORS["red"]),
    ]
    x = 70
    for label, fill, border in legend:
        draw.rounded_rectangle((x, legend_y, x + 42, legend_y + 28), radius=8, fill=fill, outline=border, width=2)
        text(draw, (x + 54, legend_y - 1), label, FONT_SMALL, COLORS["muted"])
        x += 430

    image.save(OUT, quality=95)
    print(OUT.resolve())


if __name__ == "__main__":
    main()
