"""
Convert the original VehiDE annotations (VIA format) to COCO format.

Reads Train_annotations.json and Test_annotations.json next to this file and
writes Train_annotations_coco.json and Test_annotations_coco.json.
"""

import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

# VehiDE's class name -> (our category id, our name)
CLASSES = {
    "dent": (1, "dent"),
    "paint scratch": (2, "scratch"),
    "broken glass": (3, "broken glass"),
    "lost parts": (4, "lost parts"),
    "hole": (5, "punctured"),
    "torn": (6, "torn"),
    "broken lamp": (7, "broken lights"),
}


def polygon_area(xs, ys):
    """Shoelace formula."""
    total = 0.0
    for i in range(len(xs)):
        j = (i + 1) % len(xs)
        total += xs[i] * ys[j]
        total -= xs[j] * ys[i]
    return abs(total) / 2


def convert_region(region, width, height):
    """Return a COCO annotation, or None if the region is unusable."""
    xs = [max(0.0, min(float(x), float(width))) for x in region.get("all_x", [])]
    ys = [max(0.0, min(float(y), float(height))) for y in region.get("all_y", [])]
    if region.get("class") not in CLASSES or len(xs) < 3 or len(xs) != len(ys):
        return None

    box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    area = polygon_area(xs, ys)
    if area < 1 or box[2] < 1 or box[3] < 1:
        return None

    return {
        "category_id": CLASSES[region["class"]][0],
        "segmentation": [[v for point in zip(xs, ys) for v in point]],
        "bbox": box,
        "area": area,
        "iscrowd": 0,
    }


def convert(via_path, images_dir, output_path):
    entries = json.loads(Path(via_path).read_text(encoding="utf-8")).values()
    images = []
    annotations = []
    skipped = 0

    for entry in tqdm(entries, desc=Path(via_path).name):
        file_name = entry.get("filename") or entry.get("name")
        try:
            with Image.open(Path(images_dir) / file_name) as image:
                width, height = image.size
        except (OSError, TypeError):  # missing, broken or unnamed image
            skipped += 1
            continue

        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})

        for region in entry.get("regions", []):
            annotation = convert_region(region, width, height)
            if annotation is None:
                skipped += 1
                continue
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, **annotation})

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": name} for i, name in CLASSES.values()],
    }
    Path(output_path).write_text(json.dumps(coco), encoding="utf-8")
    print(f"{output_path}: {len(images)} images, {len(annotations)} annotations, {skipped} skipped")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    convert(folder / "Train_annotations.json", folder / "train", folder / "Train_annotations_coco.json")
    convert(folder / "Test_annotations.json", folder / "test", folder / "Test_annotations_coco.json")
