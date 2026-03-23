"""
Convert VGG Image Annotator (VIA) format annotations to COCO format.

Usage:
  python data/data/convert_via_to_coco.py
  python data/data/convert_via_to_coco.py \
      --via-json data/data/Train_annotations.json \
      --images-dir data/data/train \
      --output data/data/Train_annotations_coco.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

VIA_TO_CANONICAL = {
    "dent": "dent",
    "paint scratch": "scratch",
    "broken glass": "broken glass",
    "lost parts": "lost parts",
    "hole": "punctured",
    "torn": "torn",
    "broken lamp": "broken lights",
}

CATEGORIES = [
    {"id": 1, "name": "dent"},
    {"id": 2, "name": "scratch"},
    {"id": 3, "name": "broken glass"},
    {"id": 4, "name": "lost parts"},
    {"id": 5, "name": "punctured"},
    {"id": 6, "name": "torn"},
    {"id": 7, "name": "broken lights"},
]

NAME_TO_CAT_ID = {category["name"]: category["id"] for category in CATEGORIES}


def polygon_bbox(xs, ys):
    """Return a COCO-format bounding box [x, y, w, h]."""
    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def polygon_area(xs, ys):
    """Compute polygon area with the shoelace formula."""
    area = 0.0
    for index in range(len(xs)):
        next_index = (index + 1) % len(xs)
        area += xs[index] * ys[next_index]
        area -= xs[next_index] * ys[index]
    return abs(area) / 2.0


def convert(via_json_path: str, images_dir: str, output_path: str) -> None:
    with open(via_json_path, encoding="utf-8") as file:
        via_data = json.load(file)

    coco_images = []
    coco_annotations = []
    image_id = 1
    ann_id = 1

    skipped_missing = 0
    skipped_bad_polygon = 0
    skipped_unknown_class = 0

    for entry in tqdm(list(via_data.values()), desc=f"Converting {Path(via_json_path).name}"):
        fname = entry.get("filename") or entry.get("name")
        if not fname:
            skipped_missing += 1
            continue

        img_path = os.path.join(images_dir, fname)
        if not os.path.exists(img_path):
            skipped_missing += 1
            continue

        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception:
            skipped_missing += 1
            continue

        coco_images.append(
            {
                "id": image_id,
                "file_name": fname,
                "width": width,
                "height": height,
            }
        )

        for region in entry.get("regions", []):
            via_class = region.get("class", "")
            canonical = VIA_TO_CANONICAL.get(via_class)
            if canonical is None:
                skipped_unknown_class += 1
                continue

            cat_id = NAME_TO_CAT_ID[canonical]
            xs = list(region.get("all_x", []))
            ys = list(region.get("all_y", []))

            if len(xs) < 3 or len(xs) != len(ys):
                skipped_bad_polygon += 1
                continue

            xs = [max(0.0, min(float(x), float(width))) for x in xs]
            ys = [max(0.0, min(float(y), float(height))) for y in ys]

            area = polygon_area(xs, ys)
            if area < 1.0:
                skipped_bad_polygon += 1
                continue

            segmentation = []
            for x, y in zip(xs, ys):
                segmentation.extend([x, y])

            bbox = polygon_bbox(xs, ys)
            if bbox[2] < 1.0 or bbox[3] < 1.0:
                skipped_bad_polygon += 1
                continue

            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cat_id,
                    "segmentation": [segmentation],
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        image_id += 1

    coco_out = {
        "info": {"description": "VehiDE Vehicle Damage Dataset (converted from VIA)"},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": CATEGORIES,
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(coco_out, file)

    print(f"\nSaved: {output_path}")
    print(f"  Images      : {len(coco_images)}")
    print(f"  Annotations : {len(coco_annotations)}")
    print(f"  Skipped (missing file / bad image) : {skipped_missing}")
    print(f"  Skipped (bad polygon)              : {skipped_bad_polygon}")
    print(f"  Skipped (unknown class)            : {skipped_unknown_class}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VIA annotations to COCO format")
    parser.add_argument("--via-json", default=None, help="Path to a VIA JSON annotation file")
    parser.add_argument("--images-dir", default=None, help="Directory containing the images referenced by the VIA file")
    parser.add_argument("--output", default=None, help="Output COCO JSON path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent

    if args.via_json or args.images_dir or args.output:
        if not all([args.via_json, args.images_dir, args.output]):
            parser.error("--via-json, --images-dir, and --output must be provided together")
        convert(args.via_json, args.images_dir, args.output)
        return

    convert(
        via_json_path=str(root / "Train_annotations.json"),
        images_dir=str(root / "train"),
        output_path=str(root / "Train_annotations_coco.json"),
    )
    convert(
        via_json_path=str(root / "Test_annotations.json"),
        images_dir=str(root / "test"),
        output_path=str(root / "Test_annotations_coco.json"),
    )


if __name__ == "__main__":
    main()
