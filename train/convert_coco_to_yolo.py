"""
Convert VehiDE COCO-format annotations to YOLO segmentation format.

COCO format   : segmentation as polygon [x1,y1,x2,y2,...] (pixel coords)
YOLO seg fmt  : <class_id> <x1_norm> <y1_norm> <x2_norm> <y2_norm> ...
                (all values normalised 0–1 by image dimensions)

Falls back to bounding-box corners if no polygon is available.

Output layout
-------------
data/yolo/
    train/
        images/   ← symlinks or copies of train + No_damage_train images
        labels/   ← .txt files (empty file = negative / background sample)
    val/
        images/   ← symlinks or copies of test + No_damage_test images
        labels/   ← .txt files (empty = negative sample)
    dataset.yaml  ← auto-generated YOLO dataset config

7 classes (0-indexed):
    0 dent  1 scratch  2 broken glass  3 lost parts
    4 punctured  5 torn  6 broken lights

Usage
-----
    python train/convert_coco_to_yolo.py
    python train/convert_coco_to_yolo.py --data-root data/data --out-dir data/yolo
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

# -------------------------------------------------------------------------
# Class mapping: COCO category name (normalised) → 0-indexed YOLO class id
# -------------------------------------------------------------------------

VEHIDE_CLASSES = [
    "dent",           # 0
    "scratch",        # 1
    "broken glass",   # 2
    "lost parts",     # 3
    "punctured",      # 4
    "torn",           # 5
    "broken lights",  # 6
]

# Alternative names that may appear in the JSON
_ALIASES: dict[str, str] = {
    "paint scratch": "scratch",
    "hole":          "punctured",
    "broken lamp":   "broken lights",
    "broken light":  "broken lights",
}


def _norm_name(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").replace("-", " ").strip().split())


def _cat_id_to_yolo(cats: list[dict]) -> dict[int, int]:
    """Return mapping from COCO category_id → 0-indexed YOLO class id."""
    mapping: dict[int, int] = {}
    class_index = {c: i for i, c in enumerate(VEHIDE_CLASSES)}

    for cat in cats:
        raw = _norm_name(cat["name"])
        resolved = _ALIASES.get(raw, raw)
        if resolved in class_index:
            mapping[cat["id"]] = class_index[resolved]
        else:
            # Fallback: try positional order
            pass
    return mapping


def convert_split(
    annotation_file: Path,
    images_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    copy_images: bool = True,
) -> tuple[int, int]:
    """
    Convert one COCO split to YOLO format.

    Returns (num_images_written, num_annotations_written).
    """
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    with open(annotation_file) as f:
        data = json.load(f)

    cats = data.get("categories", [])
    cat_to_yolo = _cat_id_to_yolo(cats)

    # Build per-image annotation map
    img_map: dict[int, dict] = {img["id"]: img for img in data["images"]}
    ann_map: dict[int, list] = defaultdict(list)
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        ann_map[ann["image_id"]].append(ann)

    n_images = 0
    n_anns = 0

    for img_id, img_info in img_map.items():
        src_img = images_dir / img_info["file_name"]
        if not src_img.exists():
            # Try stripping any path prefix stored in file_name
            src_img = images_dir / Path(img_info["file_name"]).name
        if not src_img.exists():
            continue

        dst_img = out_images_dir / src_img.name
        dst_lbl = out_labels_dir / (src_img.stem + ".txt")

        # Copy / link image
        if copy_images and not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        img_w = img_info["width"]
        img_h = img_info["height"]

        lines: list[str] = []
        for ann in ann_map.get(img_id, []):
            cid = ann["category_id"]
            if cid not in cat_to_yolo:
                continue
            yolo_cls = cat_to_yolo[cid]

            seg = ann.get("segmentation", [])
            # Use the largest polygon if multiple exist (handle crowd RLE too)
            polygon = max(seg, key=len) if isinstance(seg, list) and seg else []

            if len(polygon) >= 6:  # at least 3 (x,y) pairs
                # Normalise polygon coords and clamp to [0, 1]
                coords: list[float] = []
                for k in range(0, len(polygon) - 1, 2):
                    px = max(0.0, min(1.0, polygon[k]     / img_w))
                    py = max(0.0, min(1.0, polygon[k + 1] / img_h))
                    coords.extend([px, py])
                pts_str = " ".join(f"{v:.6f}" for v in coords)
                lines.append(f"{yolo_cls} {pts_str}")
            else:
                # Fallback: derive 4-corner polygon from bbox
                x, y, bw, bh = ann["bbox"]
                if bw <= 0 or bh <= 0:
                    continue
                x1 = max(0.0, min(1.0, x / img_w))
                y1 = max(0.0, min(1.0, y / img_h))
                x2 = max(0.0, min(1.0, (x + bw) / img_w))
                y2 = max(0.0, min(1.0, (y + bh) / img_h))
                lines.append(
                    f"{yolo_cls} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} "
                    f"{x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
                )

            n_anns += 1

        dst_lbl.write_text("\n".join(lines))
        n_images += 1

    return n_images, n_anns


def add_background_images(
    bg_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    copy_images: bool = True,
) -> int:
    """
    Add negative (no-damage) images.  An *empty* label file tells YOLO
    this is a background sample (no detections expected).
    """
    if not bg_dir.exists():
        return 0

    count = 0
    for img_path in sorted(bg_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        dst_img = out_images_dir / img_path.name
        dst_lbl = out_labels_dir / (img_path.stem + ".txt")
        if copy_images and not dst_img.exists():
            shutil.copy2(img_path, dst_img)
        if not dst_lbl.exists():
            dst_lbl.write_text("")  # empty = negative sample
        count += 1

    return count


def write_dataset_yaml(out_dir: Path, nc: int, names: list[str]) -> Path:
    yaml_path = out_dir / "dataset.yaml"
    lines = [
        f"path: {out_dir.resolve()}",
        "train: train/images",
        "val:   val/images",
        "",
        f"nc: {nc}",
        f"names: {names}",
    ]
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert VehiDE COCO annotations to YOLO detection format"
    )
    parser.add_argument("--data-root", default="data/data",
                        help="Root of the VehiDE dataset (contains train/, test/, *.json)")
    parser.add_argument("--out-dir", default="data/yolo",
                        help="Output directory for YOLO-format data")
    parser.add_argument("--no-copy", action="store_true",
                        help="Write label files only; skip copying images (saves space if images are already accessible)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir   = Path(args.out_dir)
    copy      = not args.no_copy

    print(f"Data root : {data_root}")
    print(f"Output    : {out_dir}")
    print(f"Copy imgs : {copy}")
    print()

    # ---- Train split ------------------------------------------------
    print("Converting TRAIN split …")
    n_img, n_ann = convert_split(
        annotation_file  = data_root / "Train_annotations_coco.json",
        images_dir       = data_root / "train",
        out_images_dir   = out_dir  / "train" / "images",
        out_labels_dir   = out_dir  / "train" / "labels",
        copy_images      = copy,
    )
    print(f"  {n_img} images,  {n_ann} annotations written")

    bg_train = add_background_images(
        bg_dir         = data_root / "No_damage_train",
        out_images_dir = out_dir   / "train" / "images",
        out_labels_dir = out_dir   / "train" / "labels",
        copy_images    = copy,
    )
    print(f"  {bg_train} background (no-damage) images added to train")

    # ---- Val split (test set) ---------------------------------------
    print("Converting VAL (test) split …")
    n_img, n_ann = convert_split(
        annotation_file  = data_root / "Test_annotations_coco.json",
        images_dir       = data_root / "test",
        out_images_dir   = out_dir  / "val" / "images",
        out_labels_dir   = out_dir  / "val" / "labels",
        copy_images      = copy,
    )
    print(f"  {n_img} images,  {n_ann} annotations written")

    bg_val = add_background_images(
        bg_dir         = data_root / "No_damage_test",
        out_images_dir = out_dir   / "val" / "images",
        out_labels_dir = out_dir   / "val" / "labels",
        copy_images    = copy,
    )
    print(f"  {bg_val} background (no-damage) images added to val")

    # ---- dataset.yaml -----------------------------------------------
    yaml_path = write_dataset_yaml(out_dir, nc=len(VEHIDE_CLASSES), names=VEHIDE_CLASSES)
    print(f"\ndataset.yaml written → {yaml_path}")
    print("\nDone. Run training with:")
    print("  python train/train_yolo.py")


if __name__ == "__main__":
    main()
