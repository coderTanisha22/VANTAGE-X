import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

from models.qwen_vlm import QwenVLMAnalyzer
from models.yolo_detector import YOLODetector

logger = logging.getLogger(__name__)

SEVERITY_ORDER = ["unknown", "minor", "moderate", "severe"]
REPAIR_URGENCY = {
    "none": "can wait",
    "minor": "can wait",
    "moderate": "soon",
    "severe": "immediate",
    "unknown": "needs assessment",
}


@dataclass
class PipelineResult:
    image_path: str
    image_width: int
    image_height: int
    damages: list = field(default_factory=list)
    detection_time: float = 0.0
    vlm_time: float = 0.0

    @property
    def is_damaged(self):
        return len(self.damages) > 0

    @property
    def overall_severity(self):
        """Severity of the worst region."""
        if not self.damages:
            return "none"
        return max((d.severity for d in self.damages), key=SEVERITY_ORDER.index)

    @property
    def repair_urgency(self):
        return REPAIR_URGENCY[self.overall_severity]

    @property
    def summary(self):
        if not self.damages:
            return "No damage regions detected."
        return f"{len(self.damages)} damage region(s) detected."


class DamagePipeline:
    """YOLO finds the damage, then Qwen (optional) describes each region."""

    def __init__(self, yolo_weights="weights/best.pt", conf_threshold=0.25, iou_threshold=0.45,
                 imgsz=640, min_mask_fraction=1e-5, run_vlm=True, vlm_settings=None):
        self.detector = YOLODetector(yolo_weights, conf_threshold, iou_threshold, imgsz)
        self.analyser = QwenVLMAnalyzer(**(vlm_settings or {})) if run_vlm else None
        self.min_mask_fraction = min_mask_fraction

    def run(self, image, conf=None, use_vlm=True):
        """Analyse one image, given as a path or a PIL image."""
        image_path = "<PIL Image>"
        if not isinstance(image, Image.Image):
            image_path = str(image)
            image = Image.open(image)
        image = image.convert("RGB")
        result = PipelineResult(image_path, image.width, image.height)

        start = time.perf_counter()
        damages = self.detector.detect(image, conf)
        result.damages = [d for d in damages if d.mask_fraction >= self.min_mask_fraction]
        result.detection_time = time.perf_counter() - start
        logger.info("YOLO found %d region(s) in %.2fs", len(result.damages), result.detection_time)

        if use_vlm and self.analyser and result.damages:
            start = time.perf_counter()
            self._add_vlm_analysis(image, result.damages)
            result.vlm_time = time.perf_counter() - start
            logger.info("VLM step took %.2fs", result.vlm_time)

        return result

    def _add_vlm_analysis(self, image, damages):
        try:
            analyses = [self.analyser.analyse_region(image, d) for d in damages]
        except Exception as e:
            # Still return the YOLO results, and don't try to load Qwen again.
            logger.warning("VLM unavailable, using YOLO results only: %s", e)
            self.analyser = None
            return

        for damage, analysis in zip(damages, analyses):
            damage.location = analysis["location"]
            damage.severity = analysis["severity"]
            damage.description = analysis["description"]
            damage.vlm_confidence = analysis["confidence"]


def load_config(path="configs/config.yaml"):
    with open(Path(__file__).parents[1] / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_pipeline(cfg, run_vlm=True):
    """Create the pipeline from configs/config.yaml."""
    yolo = cfg["yolo"]
    vlm = cfg["qwen_vlm"]
    return DamagePipeline(
        yolo_weights=os.getenv("YOLO_WEIGHTS_PATH") or yolo["weights"],
        conf_threshold=yolo["conf_threshold"],
        iou_threshold=yolo["iou_threshold"],
        imgsz=yolo["imgsz"],
        min_mask_fraction=cfg["pipeline"]["min_mask_fraction"],
        run_vlm=run_vlm and vlm["run_vlm"],
        vlm_settings={
            "model_id": vlm["model_id"],
            "dtype": vlm["dtype"],
            "max_new_tokens": vlm["max_new_tokens"],
        },
    )
