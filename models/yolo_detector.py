"""
YOLOv11-seg wrapper for fine-tuned VANTAGE-X vehicle damage detection and segmentation.

Current architecture:

    YOLOv11-seg (fine-tuned): boxes + class labels + instance masks
    Qwen2.5-VL on crops: severity + location + description

The wrapper returns DetectionOutput with DetectionResult.mask populated
for every detection.

Usage
-----
    from models.yolo_detector import YOLODetector
    detector = YOLODetector()    #loads best.pt
    out = detector.detect(pil_image)
    print(out.detections[0].mask.shape)  #(H, W) uint8
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from models.types import DetectionResult, DetectionOutput

logger = logging.getLogger(__name__)

VEHIDE_CLASSES = [
    "dent",          # YOLO 0  →  label 1
    "scratch",       # YOLO 1  →  label 2
    "broken glass",  # YOLO 2  →  label 3
    "lost parts",    # YOLO 3  →  label 4
    "punctured",     # YOLO 4  →  label 5
    "torn",          # YOLO 5  →  label 6
    "broken lights", # YOLO 6  →  label 7
]

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "results" / "training" / "yolo11seg_damage" / "weights" / "best.pt"


class YOLODetector:
    """
    Fine-tuned YOLOv11 detector for vehicle damage.

    Parameters
    ----------
    weights : str or Path
        Path to the trained YOLO weights file (best.pt).
    conf_threshold : float
        Minimum detection confidence (default 0.25).
    iou_threshold : float
        NMS IoU threshold (default 0.45).
    device : str or None
        Compute device. Defaults to 'cuda' if available else 'cpu'.
    imgsz : int
        Inference image size (should match training size, default 640).
    """

    def __init__(
        self,
        weights: Optional[str | Path] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
    ) -> None:
        self.weights = Path(weights) if weights else DEFAULT_WEIGHTS
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self._model = None

    #lazy loading

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.weights.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at: {self.weights}\n"
                "Train the model first:\n"
                "  python train/train_yolo.py"
            )
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics is required. Install with:\n"
                "  pip install ultralytics>=8.3.0"
            ) from e

        logger.info("Loading YOLOv11: %s → %s", self.weights, self.device)
        self._model = YOLO(str(self.weights))
        self._model.to(self.device)
        logger.info("YOLOv11 loaded.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        image: Image.Image,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> DetectionOutput:
        """
        Run YOLOv11-seg detection + segmentation on a PIL image.

        Parameters
        ----------
        image : PIL.Image.Image  (RGB)
        conf  : override confidence threshold for this call
        iou   : override NMS IoU threshold for this call

        Returns
        -------
        DetectionOutput  – DetectionResult.mask is populated (H, W) uint8
                        from YOLO's instance segmentation head.
        """
        self._load()

        img_np = np.array(image.convert("RGB"))
        w, h = image.size

        results = self._model.predict(
            source=img_np,
            conf=conf if conf is not None else self.conf_threshold,
            iou=iou if iou is not None else self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device,
        )

        detections: List[DetectionResult] = []
        if results and results[0].boxes is not None:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()   # (N, 4)
            scores     = results[0].boxes.conf.cpu().numpy()   # (N,)
            cls_ids    = results[0].boxes.cls.cpu().numpy().astype(int)  # (N,)

            # Instance masks from seg head — shape (N, H, W) float32 after resize
            yolo_masks = None
            if results[0].masks is not None:
                # masks.data is (N, H_mask, W_mask); resize to original image size
                import torch
                raw = results[0].masks.data.cpu()  # (N, Hm, Wm)
                # Ultralytics stores masks at model output resolution; upsample
                resized = torch.nn.functional.interpolate(
                    raw.unsqueeze(0),                   # (1, N, Hm, Wm)
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)                            # (N, H, W)
                yolo_masks = (resized.numpy() > 0.5).astype(np.uint8)  # binary

            for idx, (box, score, cls_id) in enumerate(zip(boxes_xyxy, scores, cls_ids)):
                # Clamp box to image bounds
                x1 = float(np.clip(box[0], 0, w))
                y1 = float(np.clip(box[1], 0, h))
                x2 = float(np.clip(box[2], 0, w))
                y2 = float(np.clip(box[3], 0, h))

                cls_name = (
                    VEHIDE_CLASSES[cls_id]
                    if 0 <= cls_id < len(VEHIDE_CLASSES)
                    else "unknown"
                )

                instance_mask = yolo_masks[idx] if yolo_masks is not None else None

                detections.append(
                    DetectionResult(
                        box=(x1, y1, x2, y2),
                        score=float(score),
                        label=int(cls_id) + 1,   # 1-indexed
                        phrase=cls_name,
                        mask=instance_mask,
                    )
                )

        logger.debug("YOLOv11-seg → %d detections (masks=%s)",
                    len(detections), yolo_masks is not None)
        return DetectionOutput(
            detections=detections,
            image_width=w,
            image_height=h,
        )
