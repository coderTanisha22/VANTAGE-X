"""Fine-tune YOLOv11-seg on VehiDE. Run train/convert_coco_to_yolo.py first."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/yolo/dataset.yaml")
    parser.add_argument("--model", default="yolo11l-seg.pt", help="base model to start from")
    parser.add_argument("--resume", metavar="LAST_PT", help="continue a stopped run from its last.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20, help="stop after this many epochs without improvement")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="results/training")
    parser.add_argument("--name", default="yolo11seg_damage")
    parser.add_argument("--cache", action="store_true", help="keep images in RAM")
    args = parser.parse_args()

    model = YOLO(args.resume or args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        cache=args.cache,
        resume=bool(args.resume),
        exist_ok=True,
        save_period=10,
        overlap_mask=False,
        # optimizer
        optimizer="AdamW",
        lr0=1e-3,
        lrf=0.01,
        weight_decay=5e-4,
        warmup_epochs=3,
        # augmentation
        mosaic=1.0,
        mixup=0.1,
        degrees=10.0,
        flipud=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )
    print(f"Best weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
