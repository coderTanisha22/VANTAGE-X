"""
Convert the VehiDE COCO annotations to YOLO segmentation format.

Each image gets a .txt file with one line per damage:
    <class_id> <x1> <y1> <x2> <y2> ...   (polygon, scaled to 0-1)
Undamaged images get an empty file.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

CLASSES = ["dent", "scratch", "broken glass", "lost parts", "punctured", "torn", "broken lights"]


def to_yolo_line(ann, class_id, width, height):
    polygon = max(ann["segmentation"], key=len)  # keep the largest piece
    coords = []
    for x, y in zip(polygon[::2], polygon[1::2]):
        coords += [min(max(x / width, 0), 1), min(max(y / height, 0), 1)]
    return f"{class_id} " + " ".join(f"{c:.6f}" for c in coords)


def convert_split(data_root, out_dir, coco_split, yolo_split, copy_images):
    images_dir = out_dir / yolo_split / "images"
    labels_dir = out_dir / yolo_split / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    coco = json.loads((data_root / f"{coco_split.capitalize()}_annotations_coco.json").read_text())
    class_ids = {c["id"]: CLASSES.index(c["name"]) for c in coco["categories"]}
    annotations = defaultdict(list)
    for ann in coco["annotations"]:
        annotations[ann["image_id"]].append(ann)

    count = 0
    for info in coco["images"]:
        image_path = data_root / coco_split / info["file_name"]
        if not image_path.exists():
            continue
        lines = [
            to_yolo_line(ann, class_ids[ann["category_id"]], info["width"], info["height"])
            for ann in annotations[info["id"]]
        ]
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(lines))
        if copy_images:
            shutil.copy2(image_path, images_dir)
        count += 1

    # Undamaged photos, so the model learns when to predict nothing.
    for image_path in (data_root / f"No_damage_{coco_split}").iterdir():
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            label_path.write_text("")
        if copy_images:
            shutil.copy2(image_path, images_dir)
        count += 1

    print(f"{yolo_split}: {count} images")


def main():
    parser = argparse.ArgumentParser(description="Convert VehiDE from COCO to YOLO format")
    parser.add_argument("--data-root", type=Path, default="data/data")
    parser.add_argument("--out-dir", type=Path, default="data/yolo")
    parser.add_argument("--no-copy", action="store_true", help="only write labels, don't copy images")
    args = parser.parse_args()

    convert_split(args.data_root, args.out_dir, "train", "train", not args.no_copy)
    convert_split(args.data_root, args.out_dir, "test", "val", not args.no_copy)

    (args.out_dir / "dataset.yaml").write_text(
        f"path: {args.out_dir.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )


if __name__ == "__main__":
    main()
