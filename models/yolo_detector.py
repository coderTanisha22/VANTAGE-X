from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from models.damage import DAMAGE_CLASSES, Damage


class YOLODetector:
    """Finds damaged regions with our fine-tuned YOLOv11-seg model."""

    def __init__(self, weights="weights/best.pt", conf_threshold=0.25, iou_threshold=0.45, imgsz=640):
        if not Path(weights).exists():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(weights))

        # A stock COCO model would load fine but give wrong labels and no masks.
        names = set(self.model.names.values())
        if self.model.task != "segment" or not names & set(DAMAGE_CLASSES):
            raise ValueError(f"{weights} is not a damage segmentation model (classes: {sorted(names)[:10]})")

    def detect(self, image, conf=None):
        """Return a list of Damage objects for an RGB PIL image."""
        result = self.model.predict(
            source=np.array(image),
            conf=self.conf_threshold if conf is None else conf,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        if result.masks is None:
            return []

        # Masks come out at the model's resolution, so scale them to the image.
        masks = torch.nn.functional.interpolate(
            result.masks.data.cpu().unsqueeze(0),
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        masks = (masks.numpy() > 0.5).astype(np.uint8)

        damages = []
        for box, mask in zip(result.boxes, masks):
            damages.append(
                Damage(
                    damage_type=self.model.names[int(box.cls)],
                    score=float(box.conf),
                    box=tuple(box.xyxy[0].tolist()),
                    mask=mask,
                )
            )
        return damages
