from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUTPUT = Path("outputs/patch_c_fov_architecture_diagram.jpg")


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    text: str,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    text_fill: tuple[int, int, int] = (20, 30, 45),
    title: bool = False,
) -> None:
    draw.rounded_rectangle(xy, radius=18, fill=fill, outline=outline, width=2)
    x0, y0, x1, y1 = xy
    fnt = font(25 if title else 20, bold=title)
    lines = text.split("\n")
    line_heights = []
    widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=fnt)
        widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
    total_height = sum(line_heights) + 7 * (len(lines) - 1)
    y = y0 + (y1 - y0 - total_height) // 2
    for line, width, height in zip(lines, widths, line_heights):
        draw.text((x0 + (x1 - x0 - width) // 2, y), line, font=fnt, fill=text_fill)
        y += height + 7


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    fill: tuple[int, int, int] = (65, 75, 95),
    width: int = 4,
) -> None:
    draw.line([start, end], fill=fill, width=width)
    sx, sy = start
    ex, ey = end
    if abs(ex - sx) >= abs(ey - sy):
        direction = 1 if ex >= sx else -1
        points = [(ex, ey), (ex - 14 * direction, ey - 8), (ex - 14 * direction, ey + 8)]
    else:
        direction = 1 if ey >= sy else -1
        points = [(ex, ey), (ex - 8, ey - 14 * direction), (ex + 8, ey - 14 * direction)]
    draw.polygon(points, fill=fill)


def poly_arrow(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    fill: tuple[int, int, int] = (65, 75, 95),
    width: int = 4,
) -> None:
    for a, b in zip(points, points[1:]):
        draw.line([a, b], fill=fill, width=width)
    arrow(draw, points[-2], points[-1], fill=fill, width=width)


def main() -> None:
    width, height = 2600, 1750
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    blue = (219, 235, 255)
    blue_edge = (56, 112, 185)
    orange = (255, 235, 205)
    orange_edge = (205, 120, 45)
    green = (222, 246, 226)
    green_edge = (56, 145, 78)
    red = (255, 226, 226)
    red_edge = (190, 68, 68)
    gray = (242, 245, 249)
    gray_edge = (120, 130, 145)
    purple = (236, 228, 255)
    purple_edge = (105, 80, 180)

    draw.text((70, 45), "Patch C + FoV Prior + FoV-valid Minimum Coverage", font=font(42, True), fill=(20, 30, 45))
    draw.text(
        (70, 100),
        "Otoscope video classification with DINOv2 ViT-B/14, patch validity gating, and FoV-aware losses",
        font=font(24),
        fill=(80, 90, 105),
    )

    boxes = {
        "A": (90, 230, 390, 330),
        "B": (540, 220, 900, 340),
        "D": (1060, 145, 1390, 250),
        "E": (1060, 315, 1390, 420),
        "F": (1490, 145, 1720, 245),
        "G": (1490, 315, 1720, 415),
        "H": (1810, 225, 2160, 345),
        "I": (2280, 225, 2520, 345),
        "J": (2220, 445, 2560, 545),
        "K": (1490, 555, 1840, 675),
        "L": (1980, 555, 2350, 675),
        "M": (90, 660, 440, 780),
        "N": (560, 665, 850, 775),
        "O": (1030, 690, 1360, 805),
        "P": (1500, 710, 1780, 805),
        "Q": (1900, 710, 2210, 805),
        "R": (1980, 885, 2350, 1010),
        "S": (1980, 1120, 2350, 1235),
        "T": (1980, 1345, 2350, 1455),
        "U": (1980, 1560, 2350, 1660),
        "V": (90, 1040, 470, 1170),
        "W": (650, 1010, 1040, 1120),
        "X": (650, 1195, 1100, 1325),
        "Y": (1240, 1040, 1570, 1145),
        "Z": (1240, 1210, 1570, 1315),
        "AA": (1240, 1420, 1570, 1525),
        "AB": (1980, 1015, 2350, 1095),
    }

    rounded_box(draw, boxes["A"], "Otoscope frame\n224 x 224", gray, gray_edge)
    rounded_box(draw, boxes["B"], "DINOv2 ViT-B/14", blue, blue_edge, title=True)
    rounded_box(draw, boxes["D"], "Layer 8\npatch tokens", blue, blue_edge)
    rounded_box(draw, boxes["E"], "Final\npatch tokens", blue, blue_edge)
    rounded_box(draw, boxes["F"], "LayerNorm", blue, blue_edge)
    rounded_box(draw, boxes["G"], "LayerNorm", blue, blue_edge)
    rounded_box(draw, boxes["H"], "Residual sum\nL8 + Final", purple, purple_edge, title=True)
    rounded_box(draw, boxes["I"], "Validity head\nMLP + sigmoid", orange, orange_edge)
    rounded_box(draw, boxes["J"], "Validity gate\nv_i in [0, 1]", green, green_edge)
    rounded_box(draw, boxes["K"], "Shared patch\nclassification head", orange, orange_edge)
    rounded_box(draw, boxes["L"], "Patch class probability\np_i over 7 classes", green, green_edge)
    rounded_box(draw, boxes["M"], "Learnable spatial\nposition weights\none per patch", orange, orange_edge)
    rounded_box(draw, boxes["N"], "Position weight\ns_i", green, green_edge)
    rounded_box(draw, boxes["O"], "Effective patch weight\ns_i x v_i", green, green_edge)
    rounded_box(draw, boxes["P"], "Normalize over\n256 patches", gray, gray_edge)
    rounded_box(draw, boxes["Q"], "Normalized weight\nw_i", green, green_edge)
    rounded_box(draw, boxes["R"], "Weighted patch\naggregation", green, green_edge)
    rounded_box(draw, boxes["S"], "Frame probability\nsum_i w_i p_i", green, green_edge)
    rounded_box(draw, boxes["T"], "Video probability\naverage over frames", green, green_edge)
    rounded_box(draw, boxes["U"], "Video\nclassification", green, green_edge, title=True)
    rounded_box(draw, boxes["V"], "FoV invalid mask\nblack + bright\nlow-texture patches", red, red_edge)
    rounded_box(draw, boxes["W"], "L_fov\npenalize validity\non invalid patches", red, red_edge)
    rounded_box(draw, boxes["X"], "L_fov_min_coverage\nencourage enough validity\non FoV-valid patches", red, red_edge)
    rounded_box(draw, boxes["Y"], "L_binary\npush validity\ntoward 0/1", red, red_edge)
    rounded_box(draw, boxes["Z"], "L_smooth\nspatial smoothness", red, red_edge)
    rounded_box(draw, boxes["AA"], "L_position\navoid position collapse", red, red_edge)
    rounded_box(draw, boxes["AB"], "L_frame\n7-class frame\nNLL loss", red, red_edge)

    arrow(draw, (390, 280), (540, 280))
    arrow(draw, (900, 255), (1060, 200))
    arrow(draw, (900, 305), (1060, 365))
    arrow(draw, (1390, 198), (1490, 198))
    arrow(draw, (1390, 368), (1490, 368))
    arrow(draw, (1720, 198), (1810, 260))
    arrow(draw, (1720, 368), (1810, 310))
    arrow(draw, (2160, 285), (2280, 285))
    arrow(draw, (2400, 345), (2390, 445))

    arrow(draw, (1390, 368), (1490, 615))
    arrow(draw, (1840, 615), (1980, 615))

    arrow(draw, (440, 720), (560, 720))
    arrow(draw, (850, 720), (1030, 748))
    arrow(draw, (2220, 495), (1360, 748))
    arrow(draw, (1360, 748), (1500, 758))
    arrow(draw, (1780, 758), (1900, 758))
    arrow(draw, (2160, 675), (2160, 885))
    arrow(draw, (2160, 805), (2160, 885))
    arrow(draw, (2165, 1010), (2165, 1120))
    arrow(draw, (2165, 1235), (2165, 1345))
    arrow(draw, (2165, 1455), (2165, 1560))

    arrow(draw, (470, 1105), (650, 1065), fill=red_edge)
    arrow(draw, (470, 1105), (650, 1260), fill=red_edge)
    poly_arrow(draw, [(2220, 520), (1690, 520), (1690, 1065), (1040, 1065)], fill=red_edge)
    poly_arrow(draw, [(2220, 520), (1715, 520), (1715, 1260), (1100, 1260)], fill=red_edge)
    arrow(draw, (2390, 545), (1570, 1092), fill=red_edge)
    arrow(draw, (2390, 545), (1570, 1260), fill=red_edge)
    arrow(draw, (360, 780), (1240, 1470), fill=red_edge)
    arrow(draw, (2165, 1120), (2165, 1095), fill=red_edge)

    draw.rounded_rectangle((70, 1580, 1620, 1685), radius=18, fill=(250, 252, 255), outline=(190, 198, 210), width=2)
    draw.text((95, 1600), "Training setup", font=font(24, True), fill=(20, 30, 45))
    draw.text(
        (95, 1635),
        "Frozen: patch embedding, CLS/position embeddings, transformer blocks 1-8     "
        "Trainable: blocks 9-12, final LayerNorm, patch head, validity head, spatial position weights     "
        "No CLS auxiliary head, no unknown class",
        font=font(18),
        fill=(60, 70, 85),
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, quality=95)
    print(OUTPUT.resolve())


if __name__ == "__main__":
    main()
