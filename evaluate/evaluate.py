"""
Evaluation utilities for VANTAGE-X vehicle damage detection and segmentation.

Metrics computed
----------------
  Detection (box-level):
    mAP@0.5         – COCO-style mean Average Precision at IoU=0.5
    Precision / Recall / F1 per class

  Segmentation (mask-level):
    mean IoU        – average intersection-over-union across all instances

  Classification (image-level):
    Detection accuracy – damaged vs undamaged

Architecture evaluated
----------------------
  YOLOv11-seg (detection + instance masks)
      +
  Qwen2.5-VL (optional semantic analysis)

Usage
-----
    python evaluate/evaluate.py \\
        --data-root data/data \\
        --split test

    # With Qwen2.5-VL enabled (slower but richer):
    python evaluate/evaluate.py \\
        --data-root data/data \\
        --split test \\
        --run-vlm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_):    
        return iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data.dataset import VehiDEDataset, build_transforms, VEHIDE_CLASSES

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of boxes (xyxy format).

    Parameters
    ----------
    box_a : (N, 4)
    box_b : (M, 4)

    Returns
    -------
    iou : (N, M)
    """
    box_a = np.asarray(box_a, dtype=np.float32)
    box_b = np.asarray(box_b, dtype=np.float32)

    area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])  # (N,)
    area_b = (box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])  # (M,)

    inter_x1 = np.maximum(box_a[:, None, 0], box_b[None, :, 0])  # (N, M)
    inter_y1 = np.maximum(box_a[:, None, 1], box_b[None, :, 1])
    inter_x2 = np.minimum(box_a[:, None, 2], box_b[None, :, 2])
    inter_y2 = np.minimum(box_a[:, None, 3], box_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h  # (N, M)

    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Per-class AP computation (Pascal VOC 11-point interpolation)
# ---------------------------------------------------------------------------

def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 11-point interpolation."""
    ap = 0.0
    for thresh in np.arange(0.0, 1.1, 0.1):
        p_at_r = precisions[recalls >= thresh]
        ap += float(p_at_r.max()) if p_at_r.size > 0 else 0.0
    return ap / 11.0


def compute_detection_metrics(
    all_predictions: List[Dict],
    all_targets: List[Dict],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> Dict:
    """
    Compute per-class AP and overall mAP.

    Parameters
    ----------
    all_predictions : list of dicts, each with:
        - 'boxes'   : (N, 4) np array, xyxy
        - 'scores'  : (N,) np array
        - 'labels'  : (N,) np array (1-indexed)
    all_targets : list of dicts, each with:
        - 'boxes'  : (M, 4) np array, xyxy
        - 'labels' : (M,) np array (1-indexed)

    Returns
    -------
    dict with keys: per_class_ap, mAP, per_class_precision, per_class_recall
    """
    aps: Dict[int, float] = {}

    for cls in range(1, num_classes + 1):
        tp_list: List[int] = []
        fp_list: List[int] = []
        score_list: List[float] = []
        n_gt = 0

        for preds, targets in zip(all_predictions, all_targets):
            gt_mask = targets["labels"] == cls
            gt_boxes = targets["boxes"][gt_mask]
            n_gt += len(gt_boxes)

            pred_mask = preds["labels"] == cls
            if not pred_mask.any():
                continue
            pred_boxes = preds["boxes"][pred_mask]
            pred_scores = preds["scores"][pred_mask]

            # Sort by score descending
            order = np.argsort(-pred_scores)
            pred_boxes = pred_boxes[order]
            pred_scores = pred_scores[order]

            matched_gt = set()
            for pb, ps in zip(pred_boxes, pred_scores):
                score_list.append(float(ps))
                if len(gt_boxes) == 0:
                    tp_list.append(0)
                    fp_list.append(1)
                    continue
                ious = box_iou(pb[None], gt_boxes)[0]  # (M,)
                best_gt = int(np.argmax(ious))
                if ious[best_gt] >= iou_threshold and best_gt not in matched_gt:
                    tp_list.append(1)
                    fp_list.append(0)
                    matched_gt.add(best_gt)
                else:
                    tp_list.append(0)
                    fp_list.append(1)

        if n_gt == 0:
            aps[cls] = float("nan")
            continue

        if not score_list:
            aps[cls] = 0.0
            continue

        order = np.argsort(-np.array(score_list))
        tp_cumsum = np.cumsum(np.array(tp_list)[order].astype(float))
        fp_cumsum = np.cumsum(np.array(fp_list)[order].astype(float))

        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-9)
        recalls = tp_cumsum / (n_gt + 1e-9)

        aps[cls] = compute_ap(recalls, precisions)

    valid_aps = [v for v in aps.values() if not np.isnan(v)]
    mAP = float(np.mean(valid_aps)) if valid_aps else 0.0

    return {
        "per_class_ap": {VEHIDE_CLASSES[cls - 1]: round(ap, 4) for cls, ap in aps.items()},
        "mAP": round(mAP, 4),
    }


# ---------------------------------------------------------------------------
# Pipeline evaluation (YOLOv11-seg + optional Qwen)
# ---------------------------------------------------------------------------

def evaluate_pipeline(
    pipeline,
    data_loader: DataLoader,
    iou_threshold: float = 0.5,
    max_images: Optional[int] = None,
) -> Dict:
    """
    Evaluate DamagePipeline (YOLOv11-seg + optional Qwen) against COCO ground-truth.

    Computes:
      - box-level mAP / Precision / Recall at *iou_threshold*
      - mask-level mean IoU (when GT polygon masks are available)
      - per-image damage detection accuracy (damaged vs undamaged)

    Parameters
    ----------
    pipeline       : DamagePipeline instance
    data_loader    : DataLoader yielding (image_tensor, target_dict) pairs
    iou_threshold  : IoU threshold for box matching

    Returns
    -------
    dict with keys: mAP, per_class_ap, mean_mask_iou, detection_accuracy,
                    precision, recall, num_evaluated
    """
    from PIL import Image as PILImage

    all_preds: List[Dict] = []
    all_targets: List[Dict] = []
    mask_ious: List[float] = []
    correct_damage_calls: int = 0
    total_images: int = 0

    # Map a predicted damage_type string -> integer label (1-indexed).
    # damage_type comes from the detector's own class names, so these should all
    # hit; the aliases cover annotation files that use the raw VIA vocabulary.
    _type_to_label: Dict[str, int] = {
        name.lower(): idx for idx, name in enumerate(VEHIDE_CLASSES, start=1)
    }
    _type_to_label.update({
        "paint scratch": 2,
        "hole": 5,
        "broken lamp": 7,
        "broken light": 7,
    })

    # Label 0 is not a real class, so an unmapped prediction can never match a
    # ground-truth box. Previously these fell back to label 1, which silently
    # relabelled every unknown prediction as "dent" and destroyed per-class AP.
    _UNMAPPED_LABEL = 0
    unmapped_types: set = set()

    def _label_for(damage_type: str) -> int:
        key = (damage_type or "").lower().strip()
        label = _type_to_label.get(key)
        if label is None:
            unmapped_types.add(key)
            return _UNMAPPED_LABEL
        return label

    for batch_images, batch_targets in tqdm(data_loader, desc="Evaluating", unit="batch"):
        if max_images is not None and total_images >= max_images:
            break
        for img_tensor, tgt in zip(batch_images, batch_targets):
            if max_images is not None and total_images >= max_images:
                break
            # Convert tensor → PIL
            img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_pil = PILImage.fromarray(img_np)

            result = pipeline.run(img_pil)

            pred_boxes  = np.array([list(d.box)           for d in result.damage_instances], dtype=np.float32).reshape(-1, 4)
            pred_scores = np.array([d.detection_score     for d in result.damage_instances], dtype=np.float32)
            pred_masks  = [d.mask                         for d in result.damage_instances]

            # Map predicted damage_type -> class label. _label_for returns
            # _UNMAPPED_LABEL for unrecognised types so they cannot match a
            # ground-truth box instead of being relabelled as class 1.
            pred_labels = np.array(
                [_label_for(d.damage_type) for d in result.damage_instances],
                dtype=np.int64,
            ) if result.damage_instances else np.zeros(0, dtype=np.int64)

            gt_boxes  = tgt["boxes"].numpy().reshape(-1, 4)
            # Use actual per-instance class labels from the dataset
            gt_labels = tgt["labels"].numpy().astype(np.int64) if "labels" in tgt else np.ones(len(gt_boxes), dtype=np.int64)
            gt_masks  = tgt.get("masks")  # may be None or tensor (M, H, W)

            all_preds.append({"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels})
            all_targets.append({"boxes": gt_boxes, "labels": gt_labels})

            # ---- Mask IoU ------------------------------------------------
            if gt_masks is not None and len(pred_boxes) > 0 and len(gt_boxes) > 0:
                gt_masks_np = gt_masks.numpy().astype(np.uint8)  # (M, H, W)
                box_ious_mat = box_iou(pred_boxes, gt_boxes)     # (N, M)
                for i, pmask in enumerate(pred_masks):
                    best_j = int(np.argmax(box_ious_mat[i]))
                    if box_ious_mat[i, best_j] >= iou_threshold:
                        # Resize pred mask to gt resolution if needed
                        pm = pmask
                        gm = gt_masks_np[best_j]
                        if pm.shape != gm.shape:
                            from PIL import Image as _I
                            pm = np.array(
                                _I.fromarray(pm).resize(
                                    (gm.shape[1], gm.shape[0]),
                                    resample=_I.NEAREST,
                                )
                            )
                        mask_ious.append(mask_iou(pm, gm))

            # ---- Damage detection accuracy (image-level) -----------------
            gt_has_damage = len(gt_boxes) > 0
            pred_has_damage = result.is_damaged
            if gt_has_damage == pred_has_damage:
                correct_damage_calls += 1
            total_images += 1

    if unmapped_types:
        logger.warning(
            "Predictions used %d damage type(s) with no ground-truth class mapping: %s",
            len(unmapped_types),
            sorted(unmapped_types),
        )

    # Box-level metrics – evaluate all 7 damage classes
    det_metrics = compute_detection_metrics(
        all_preds, all_targets,
        num_classes=len(VEHIDE_CLASSES),
        iou_threshold=iou_threshold,
    )

    mean_mask_iou = float(np.mean(mask_ious)) if mask_ious else 0.0
    detection_accuracy = correct_damage_calls / total_images if total_images > 0 else 0.0

    return {
        **det_metrics,
        "mean_mask_iou":       round(mean_mask_iou, 4),
        "detection_accuracy":  round(detection_accuracy, 4),
        "num_evaluated":       total_images,
        "num_masks_evaluated": len(mask_ious),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the YOLOv11-seg (+ optional Qwen VLM) pipeline"
    )
    # ---- Data ----
    parser.add_argument("--data-root",  default="data/data",
                        help="Root directory of the dataset")
    parser.add_argument("--split",      default="test", choices=["train", "test"])
    parser.add_argument("--damaged-only", action="store_true",
                        help="Only evaluate images that have at least one GT annotation")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Limit evaluation to first N images (default: all)")
    # ---- YOLO detector ----
    parser.add_argument("--weights",        default=None,
                        help="Path to YOLO best weights "
                             "(default: weights/best.pt)")
    parser.add_argument("--conf",           type=float, default=0.25,
                        help="YOLO confidence threshold (default: 0.25)")
    # ---- VLM ----
    parser.add_argument("--run-vlm",    action="store_true",
                        help="Run Qwen2.5-VL on each crop for severity/location (slow)")
    # ---- Metrics ----
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    # ---- Loader ----
    parser.add_argument("--batch-size",  type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    # ---- Output ----
    parser.add_argument("--output", default=None,
                        help="Save JSON results to this path")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    ann_file = (
        "Test_annotations_coco.json"
        if args.split == "test"
        else "Train_annotations_coco.json"
    )
    dataset = VehiDEDataset(
        dataset_root=args.data_root,
        split=args.split,
        annotation_file=ann_file,
        transforms=build_transforms(train=False, normalize=False),
    )

    # Optionally filter to images that have at least one annotation
    if args.damaged_only:
        annotated_ids = set()
        for ann in dataset.coco.dataset.get("annotations", []):
            annotated_ids.add(ann["image_id"])
        filtered_indices = [
            i for i, img_id in enumerate(dataset.image_ids)
            if img_id in annotated_ids
        ]
        dataset = torch.utils.data.Subset(dataset, filtered_indices)
        logger.info("Filtered to %d images with damage annotations.", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda b: tuple(zip(*b)),
    )

    from pipeline.damage_pipeline import DamagePipeline

    pl = DamagePipeline(
        yolo_weights   = args.weights,
        conf_threshold = args.conf,
        run_vlm        = args.run_vlm,
    )

    max_images = args.max_images
    total_available = len(dataset)
    logger.info(
        "Evaluating pipeline on '%s' split  (images: %s)  [detector: YOLOv11-seg]",
        args.split,
        max_images if max_images else total_available,
    )
    metrics = evaluate_pipeline(
        pl, loader,
        iou_threshold=args.iou_threshold,
        max_images=max_images,
    )
    logger.info("Pipeline evaluation complete.")

    # ---- False-positive rate on undamaged images -----------------------
    no_damage_dir = Path(args.data_root) / (
        "No_damage_test" if args.split == "test" else "No_damage_train"
    )
    if no_damage_dir.exists():
        from PIL import Image as _PIL
        fp = 0
        total_clean = 0
        logger.info("Evaluating false-positive rate on %s …", no_damage_dir)
        for img_file in sorted(no_damage_dir.iterdir()):
            # --max-images caps this sweep too; otherwise a quick run on N
            # annotated images still pays for every clean image in the folder.
            if max_images is not None and total_clean >= max_images:
                break
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                img = _PIL.open(img_file).convert("RGB")
                res = pl.run(img)
                if res.is_damaged:
                    fp += 1
                total_clean += 1
            except Exception:
                continue
        if total_clean > 0:
            fpr = round(fp / total_clean, 4)
            logger.info(
                "False-positive rate: %d / %d = %.1f%%", fp, total_clean, fpr * 100
            )
            metrics["false_positive_rate"]   = fpr
            metrics["false_positives"]        = fp
            metrics["num_clean_evaluated"]    = total_clean

    print(json.dumps(metrics, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2))
        logger.info("Results saved to %s", out_path)
