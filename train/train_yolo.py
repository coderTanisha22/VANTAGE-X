"""
Fine-tune YOLOv11-seg on the VehiDE vehicle damage dataset.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

VEHIDE_CLASSES = [
    "dent",
    "scratch",
    "broken glass",
    "lost parts",
    "punctured",
    "torn",
    "broken lights",
]

_INSTANCE_COUNTS = [4709, 12266, 1824, 2370, 2006, 4545, 2324]


def compute_class_weights(counts: list[int]) -> list[float]:
    """Compute inverse-frequency class weights for reporting and analysis."""
    inv = [1.0 / count for count in counts]
    mean_inv = sum(inv) / len(inv)
    return [round(weight / mean_inv, 4) for weight in inv]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11-seg on the VehiDE dataset")
    parser.add_argument("--data", default="data/yolo/dataset.yaml", help="Path to dataset.yaml")
    parser.add_argument("--model", default="yolo11l-seg.pt", help="Base YOLO segmentation model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="results/training")
    parser.add_argument("--name", default="yolo11seg_damage")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = get_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics>=8.3.0")
        sys.exit(1)

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        logger.error(
            "dataset.yaml not found at: %s\nRun the conversion script first:\n  python train/convert_coco_to_yolo.py",
            data_yaml,
        )
        sys.exit(1)

    if not args.no_class_weights:
        class_weights = compute_class_weights(_INSTANCE_COUNTS)
        logger.info("Class frequency summary: %s", dict(zip(VEHIDE_CLASSES, class_weights)))
        logger.info(
            "Per-class weights are reported for reporting only; the default Ultralytics trainer is not applying them here."
        )

    if args.resume:
        last_ckpt = Path(args.project) / args.name / "weights" / "last.pt"
        if not last_ckpt.exists():
            last_ckpt = Path("runs/segment") / args.project / args.name / "weights" / "last.pt"
        if not last_ckpt.exists():
            logger.error("No checkpoint to resume from: %s", last_ckpt)
            sys.exit(1)
        logger.info("Resuming from: %s", last_ckpt)
        model = YOLO(str(last_ckpt))
    else:
        logger.info("Loading base model: %s", args.model)
        model = YOLO(args.model)

    train_kwargs = dict(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        resume=args.resume,
        cache=args.cache,
        mosaic=1.0,
        copy_paste=0.0,
        mixup=0.1,
        degrees=10.0,
        flipud=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        optimizer="AdamW",
        lr0=1e-3,
        lrf=0.01,
        weight_decay=5e-4,
        warmup_epochs=3,
        plots=True,
        save=True,
        save_period=10,
        val=True,
        exist_ok=True,
        overlap_mask=False,
    )

    logger.info("Starting training...")
    logger.info("Model  : %s", args.model)
    logger.info("Data   : %s", data_yaml)
    logger.info("Epochs : %d (patience=%d)", args.epochs, args.patience)
    logger.info("Batch  : %d @ %dpx", args.batch, args.imgsz)
    logger.info("Device : %s", args.device)
    logger.info("Output : %s/%s", args.project, args.name)

    model.train(**train_kwargs)

    best_ckpt = Path(args.project) / args.name / "weights" / "best.pt"
    logger.info("Training complete.")
    logger.info("Best checkpoint: %s", best_ckpt)
    logger.info(
        "To evaluate: python evaluate/evaluate.py --weights %s --data-root data/data",
        best_ckpt,
    )


if __name__ == "__main__":
    main()
