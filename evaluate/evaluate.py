"""
Evaluate the detector on the VehiDE test or train split.

Run it with: python main.py evaluate --split test

Qwen is not used here because it doesn't change any of these metrics.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

from models.damage import DAMAGE_CLASSES


def load_samples(data_root, split, damaged_only=False, max_images=None):
    """Yield (image, boxes, labels, masks) for each annotated image."""
    coco = COCO(str(Path(data_root) / f"{split.capitalize()}_annotations_coco.json"))
    image_ids = sorted(coco.getImgIds())
    if damaged_only:
        image_ids = [i for i in image_ids if coco.getAnnIds(imgIds=i)]

    for image_id in tqdm(image_ids[:max_images], desc="Evaluating"):
        path = Path(data_root) / split / coco.loadImgs(image_id)[0]["file_name"]
        try:
            image = Image.open(path).convert("RGB")
        except OSError:
            print(f"Skipping unreadable image: {path}")
            continue

        anns = coco.loadAnns(coco.getAnnIds(imgIds=image_id))
        boxes = np.array([a["bbox"] for a in anns], dtype=float).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]  # x, y, w, h -> x1, y1, x2, y2
        labels = np.array([a["category_id"] for a in anns], dtype=int)
        masks = [coco.annToMask(a) for a in anns]
        yield image, boxes, labels, masks


def box_iou(a, b):
    """IoU of every box in a with every box in b (x1, y1, x2, y2)."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)

    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def average_precision(samples, label, iou_threshold):
    """11-point average precision for one class. None if the class never appears."""
    scores = []
    hits = []  # 1 = true positive, 0 = false positive
    num_gt = 0

    for s in samples:
        gt_boxes = s["gt_boxes"][s["gt_labels"] == label]
        num_gt += len(gt_boxes)

        is_class = s["labels"] == label
        order = np.argsort(-s["scores"][is_class])
        boxes = s["boxes"][is_class][order]
        ious = box_iou(boxes, gt_boxes)
        matched = set()
        for i, score in enumerate(s["scores"][is_class][order]):
            best = int(ious[i].argmax()) if len(gt_boxes) else None
            hit = best is not None and ious[i, best] >= iou_threshold and best not in matched
            if hit:
                matched.add(best)
            scores.append(score)
            hits.append(int(hit))

    if num_gt == 0:
        return None
    if not scores:
        return 0.0

    hits = np.array(hits)[np.argsort(-np.array(scores))]
    true_positives = np.cumsum(hits)
    precision = true_positives / np.arange(1, len(hits) + 1)
    recall = true_positives / num_gt
    return float(np.mean([precision[recall >= t].max(initial=0) for t in np.arange(11) / 10]))


def evaluate(pipeline, data_root, split="test", iou_threshold=0.5, damaged_only=False, max_images=None):
    samples = []
    mask_ious = []
    correct = 0

    for image, gt_boxes, gt_labels, gt_masks in load_samples(data_root, split, damaged_only, max_images):
        result = pipeline.run(image, use_vlm=False)
        damages = result.damages
        boxes = np.array([d.box for d in damages], dtype=float).reshape(-1, 4)

        samples.append({
            "boxes": boxes,
            "scores": np.array([d.score for d in damages]),
            "labels": np.array([DAMAGE_CLASSES.index(d.damage_type) + 1 for d in damages], dtype=int),
            "gt_boxes": gt_boxes,
            "gt_labels": gt_labels,
        })
        correct += result.is_damaged == (len(gt_boxes) > 0)

        # Compare each predicted mask with the ground truth box it overlaps most.
        if len(gt_boxes):
            for damage, ious in zip(damages, box_iou(boxes, gt_boxes)):
                best = ious.argmax()
                if ious[best] >= iou_threshold:
                    mask_ious.append(mask_iou(damage.mask, gt_masks[best]))

    per_class_ap = {
        name: average_precision(samples, label, iou_threshold)
        for label, name in enumerate(DAMAGE_CLASSES, start=1)
    }
    found = [ap for ap in per_class_ap.values() if ap is not None]
    return {
        "per_class_ap": {k: None if v is None else round(v, 4) for k, v in per_class_ap.items()},
        "mAP": round(float(np.mean(found)), 4) if found else 0.0,
        "mean_mask_iou": round(float(np.mean(mask_ious)), 4) if mask_ious else 0.0,
        "detection_accuracy": round(correct / len(samples), 4) if samples else 0.0,
        "num_evaluated": len(samples),
        "num_masks_evaluated": len(mask_ious),
    }


def false_positive_rate(pipeline, data_root, split="test", max_images=None):
    """How often damage is reported on photos of undamaged cars."""
    paths = sorted((Path(data_root) / f"No_damage_{split}").iterdir())[:max_images]
    false_positives = 0
    total = 0
    for path in tqdm(paths, desc="Clean images"):
        try:
            result = pipeline.run(path, use_vlm=False)
        except OSError:
            print(f"Skipping unreadable image: {path}")
            continue
        false_positives += result.is_damaged
        total += 1
    return {
        "false_positive_rate": round(false_positives / total, 4) if total else 0.0,
        "false_positives": false_positives,
        "num_clean_evaluated": total,
    }
