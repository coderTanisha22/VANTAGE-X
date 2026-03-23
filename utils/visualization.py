"""
Visualisation utilities for VANTAGE-X results.

Provides:
  draw_results(image_path, pipeline_result) → PIL Image
  overlay_masks(image, masks, ...)          → PIL Image

Colour scheme
-------------
  Boxes  : solid rectangle with damage-type-specific colour
  Masks  : semi-transparent fill at 40% opacity
  Labels : text badge above each box
"""

from __future__ import annotations

import colorsys
import random
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Colour palette generation
# ---------------------------------------------------------------------------

DAMAGE_TYPE_COLOURS: dict = {
    "dent":          (255, 165,   0),   # orange
    "scratch":       (255, 255,   0),   # yellow
    "broken glass":  ( 70, 130, 180),   # steel blue
    "lost parts":    (220,  20,  60),   # crimson
    "punctured":     (148,   0, 211),   # violet
    "torn":          (255,  99,  71),   # tomato
    "broken lights": (  0, 206, 209),   # dark turquoise
    "no damage":     ( 50, 205,  50),   # lime green
    "unknown":       (200, 200, 200),   # grey
}


def _get_colour(damage_type: str) -> Tuple[int, int, int]:
    key = damage_type.lower().strip()
    if key in DAMAGE_TYPE_COLOURS:
        return DAMAGE_TYPE_COLOURS[key]
    # Hash-based deterministic colour for unknown types
    h = hash(key) % 360 / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.8, 0.9)
    return (int(r * 255), int(g * 255), int(b * 255))


def _try_load_font(size: int = 16) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except IOError:
        pass
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", size)
    except IOError:
        pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------

def overlay_masks(
    image: Image.Image,
    masks: List[np.ndarray],
    colours: Optional[List[Tuple[int, int, int]]] = None,
    alpha: float = 0.40,
) -> Image.Image:
    """
    Overlay a list of binary masks onto *image*.

    Parameters
    ----------
    image   : base PIL Image (RGB)
    masks   : list of (H, W) uint8 / bool arrays
    colours : optional list of (R, G, B) per mask
    alpha   : opacity of mask fills

    Returns
    -------
    PIL Image with coloured mask overlays
    """
    vis = image.convert("RGBA")

    for i, mask in enumerate(masks):
        colour = colours[i] if colours else _get_colour(str(i))
        mask_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        mask_data = np.zeros((*mask.shape, 4), dtype=np.uint8)
        mask_bool = mask.astype(bool)
        mask_data[mask_bool] = (*colour, int(255 * alpha))
        mask_data[~mask_bool] = (0, 0, 0, 0)
        mask_layer = Image.fromarray(mask_data, mode="RGBA")
        vis = Image.alpha_composite(vis, mask_layer)

    return vis.convert("RGB")


def draw_results(
    image_path: Union[str, Path, Image.Image],
    pipeline_result,            # PipelineResult from damage_pipeline
    font_size: int = 16,
    box_width: int = 3,
    show_score: bool = True,
) -> Image.Image:
    """
    Draw bounding boxes, masks, and labels onto the image.

    Parameters
    ----------
    image_path      : source image path or PIL Image
    pipeline_result : PipelineResult from DamagePipeline.run()
    font_size       : font size for label text
    box_width       : bounding box stroke width
    show_score      : include detection confidence in label

    Returns
    -------
    Annotated PIL Image
    """
    if isinstance(image_path, (str, Path)):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    instances = pipeline_result.damage_instances
    if not instances:
        return image

    # --- Overlay masks ---
    masks = [d.mask for d in instances]
    colours = [_get_colour(d.damage_type) for d in instances]
    image = overlay_masks(image, masks, colours=colours, alpha=0.40)

    draw = ImageDraw.Draw(image)
    font = _try_load_font(font_size)

    for dmg, colour in zip(instances, colours):
        x1, y1, x2, y2 = [int(v) for v in dmg.box]

        # Bounding box
        for offset in range(box_width):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=colour,
            )

        # Label badge
        label_parts = [dmg.damage_type or dmg.detection_phrase]
        if dmg.severity and dmg.severity != "unknown":
            label_parts.append(dmg.severity)
        if show_score:
            label_parts.append(f"{dmg.detection_score:.2f}")
        label_text = " | ".join(label_parts)

        # Compute text size
        try:
            bbox_text = font.getbbox(label_text)
            tw = bbox_text[2] - bbox_text[0]
            th = bbox_text[3] - bbox_text[1]
        except AttributeError:
            tw, th = font.getsize(label_text)

        pad = 4
        badge_x1 = x1
        badge_y1 = max(0, y1 - th - 2 * pad)
        badge_x2 = x1 + tw + 2 * pad
        badge_y2 = y1

        # Badge background
        draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], fill=colour)
        # Badge text (black for readability)
        draw.text(
            (badge_x1 + pad, badge_y1 + pad),
            label_text,
            fill=(0, 0, 0),
            font=font,
        )

    # Overall severity watermark (bottom left)
    watermark = (
        f"Severity: {pipeline_result.overall_severity.upper()}  |  "
        f"Regions: {pipeline_result.num_damage_regions}"
    )
    wm_font = _try_load_font(font_size + 4)
    wm_x, wm_y = 10, image.height - font_size - 20
    draw.text((wm_x + 1, wm_y + 1), watermark, fill=(0, 0, 0), font=wm_font)
    draw.text((wm_x, wm_y), watermark, fill=(255, 255, 255), font=wm_font)

    return image
