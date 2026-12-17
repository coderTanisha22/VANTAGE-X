"""
YOLOv11-seg wrapper for fine-tuned VANTAGE-X vehicle damage detection and segmentation.

Current architecture:

    YOLOv11-seg (fine-tuned): boxes + class labels + instance masks
    Qwen2.5-VL on crops: severity + location + description

The wrapper returns DetectionOutput with DetectionResult.mask populated
for every detection.

Class names are read from the checkpoint itself rather than assumed, and the
checkpoint is validated at load time. Loading a stock COCO model by mistake
would otherwise silently reinterpret its class ids as damage types.

Usage
-----
    from models.yolo_detector import YOLODetector
    detector = YOLODetector()    # loads weights/best.pt
    out = detector.detect(pil_image)
    print(out.detections[0].mask.shape)  # (H, W) uint8
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.types import DetectionOutput, DetectionResult

logger = logging.getLogger(__name__)

VEHIDE_CLASSES = [
    "dent",          # YOLO 0  ->  label 1
    "scratch",       # YOLO 1  ->  label 2
    "broken glass",  # YOLO 2  ->  label 3
    "lost parts",    # YOLO 3  ->  label 4
    "punctured",     # YOLO 4  ->  label 5
    "torn",          # YOLO 5  ->  label 6
    "broken lights", # YOLO 6  ->  label 7
]

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "best.pt"


class WeightsValidationError(RuntimeError):
    """Raised when a checkpoint is not a usable vehicle-damage segmentation model."""


class YOLODetector:
    """
    Fine-tuned YOLOv11-seg detector for vehicle damage.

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
    strict_weights : bool
        Reject checkpoints whose class names do not look like damage classes.
        Leave enabled unless you are deliberately experimenting with another
        model; disabling it allows silently mislabelled predictions.
    """

    def __init__(
        self,
        weights: Optional[Union[str, Path]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
        strict_weights: bool = True,
    ) -> None:
        self.weights = Path(weights) if weights else DEFAULT_WEIGHTS
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.strict_weights = strict_weights

        self._model = None
        # Populated from the checkpoint at load time; VEHIDE_CLASSES is only a
        # fallback for checkpoints that carry no name metadata.
        self.class_names: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _validate_checkpoint(self, model) -> None:
        """Ensure the loaded checkpoint can actually produce damage masks."""
        task = getattr(model, "task", None)
        names = dict(getattr(model, "names", {}) or {})

        if not names:
            logger.warning(
                "Checkpoint %s carries no class names; falling back to VEHIDE_CLASSES.",
                self.weights,
            )
            names = dict(enumerate(VEHIDE_CLASSES))

        expected = {name.lower() for name in VEHIDE_CLASSES}
        actual = {str(name).lower() for name in names.values()}
        overlap = expected & actual

        if self.strict_weights and not overlap:
            raise WeightsValidationError(
                f"{self.weights} does not look like a vehicle-damage model.\n"
                f"  expected classes : {sorted(expected)}\n"
                f"  checkpoint classes: {sorted(actual)[:10]}\n"
                "Using it would reinterpret unrelated class ids as damage types. "
                "Point yolo.weights in configs/config.yaml at the fine-tuned "
                "segmentation checkpoint, or pass strict_weights=False to override."
            )

        if self.strict_weights and task != "segment":
            raise WeightsValidationError(
                f"{self.weights} has task={task!r}, but the pipeline needs a "
                "segmentation model ('segment') to produce instance masks. "
                "Pass strict_weights=False to run detection-only."
            )

        if task != "segment":
            logger.warning(
                "Checkpoint task is %r, not 'segment'; masks will be empty.", task
            )

        missing = expected - actual
        if missing:
            logger.warning("Checkpoint is missing expected damage classes: %s", sorted(missing))

        self.class_names = {int(k): str(v) for k, v in names.items()}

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
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required. Install with:\n"
                "  pip install ultralytics>=8.3.0"
            ) from exc

        logger.info("Loading YOLOv11-seg: %s -> %s", self.weights, self.device)
        model = YOLO(str(self.weights))
        self._validate_checkpoint(model)
        model.to(self.device)
        self._model = model
        logger.info("YOLOv11-seg loaded (classes: %s).", list(self.class_names.values()))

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
        DetectionOutput - DetectionResult.mask is populated (H, W) uint8
                          from YOLO's instance segmentation head.
        """
        self._load()

        img_np = np.array(image.convert("RGB"))
        width, height = image.size

        results = self._model.predict(
            source=img_np,
            conf=conf if conf is not None else self.conf_threshold,
            iou=iou if iou is not None else self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device,
        )

        detections: List[DetectionResult] = []
        if not results or results[0].boxes is None:
            return DetectionOutput(detections=[], image_width=width, image_height=height)

        result = results[0]
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()               # (N, 4)
        scores = result.boxes.conf.cpu().numpy()                   # (N,)
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)       # (N,)

        # Instance masks from the seg head, upsampled to the original image size.
        # Ultralytics emits masks at model output resolution, not source resolution.
        yolo_masks = None
        if result.masks is not None:
            raw = result.masks.data.cpu()                          # (N, Hm, Wm)
            resized = torch.nn.functional.interpolate(
                raw.unsqueeze(0),                                  # (1, N, Hm, Wm)
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)                                           # (N, H, W)
            yolo_masks = (resized.numpy() > 0.5).astype(np.uint8)

        for index, (box, score, cls_id) in enumerate(zip(boxes_xyxy, scores, cls_ids)):
            x1 = float(np.clip(box[0], 0, width))
            y1 = float(np.clip(box[1], 0, height))
            x2 = float(np.clip(box[2], 0, width))
            y2 = float(np.clip(box[3], 0, height))

            class_name = self.class_names.get(int(cls_id), "unknown")

            instance_mask = None
            if yolo_masks is not None and index < len(yolo_masks):
                instance_mask = yolo_masks[index]

            detections.append(
                DetectionResult(
                    box=(x1, y1, x2, y2),
                    score=float(score),
                    label=int(cls_id) + 1,   # 1-indexed to match COCO ground truth
                    phrase=class_name,
                    mask=instance_mask,
                )
            )

        logger.debug(
            "YOLOv11-seg -> %d detections (masks=%s)", len(detections), yolo_masks is not None
        )
        return DetectionOutput(
            detections=detections,
            image_width=width,
            image_height=height,
        )
