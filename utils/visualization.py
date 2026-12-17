import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLOURS = {
    "dent": (255, 165, 0),
    "scratch": (255, 255, 0),
    "broken glass": (70, 130, 180),
    "lost parts": (220, 20, 60),
    "punctured": (148, 0, 211),
    "torn": (255, 99, 71),
    "broken lights": (0, 206, 209),
}
GREY = (200, 200, 200)
MASK_ALPHA = 102  # 40% of 255


def load_font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_results(image, result):
    """Draw the mask, box and label of every damaged region on the image."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    if not result.damages:
        return image

    image = image.convert("RGBA")
    for d in result.damages:
        layer = np.zeros((image.height, image.width, 4), dtype=np.uint8)
        layer[d.mask == 1] = (*COLOURS.get(d.damage_type, GREY), MASK_ALPHA)
        image = Image.alpha_composite(image, Image.fromarray(layer))
    image = image.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = load_font(16)
    for d in result.damages:
        colour = COLOURS.get(d.damage_type, GREY)
        x1, y1, x2, y2 = [int(v) for v in d.box]
        for i in range(3):
            draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=colour)

        label = d.damage_type
        if d.severity != "unknown":
            label += f" | {d.severity}"
        label += f" | {d.score:.2f}"

        left, top, right, bottom = font.getbbox(label)
        label_y = max(0, y1 - (bottom - top) - 8)
        # max() keeps the label box valid when the damage touches the top edge
        draw.rectangle([x1, label_y, x1 + (right - left) + 8, max(label_y, y1)], fill=colour)
        draw.text((x1 + 4, label_y + 4), label, fill=(0, 0, 0), font=font)

    caption = f"Severity: {result.overall_severity.upper()}  |  Regions: {len(result.damages)}"
    font = load_font(20)
    y = image.height - 36
    draw.text((11, y + 1), caption, fill=(0, 0, 0), font=font)  # shadow
    draw.text((10, y), caption, fill=(255, 255, 255), font=font)
    return image
