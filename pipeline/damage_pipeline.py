"""
DamagePipeline - end-to-end VANTAGE-X vehicle damage detection, segmentation, and analysis.

Architecture  (YOLOv11-seg -> VLM-on-crops)
-------------------------------------------
  Image path or PIL Image
        |
        v
  YOLOv11l-seg  (fine-tuned on 7 damage classes)
    Single-pass detection + instance segmentation
    Outputs: bounding boxes, class labels, and pixel masks
        |
        v
  QwenVLMAnalyzer  [optional, per-crop only]
    Runs on small cropped regions, not the full image
    Provides: severity, car-part location, and description
    damage_type is taken from YOLO, not the VLM
        |
        v
  PipelineResult
    unified output (boxes, masks, labels, severity, explanation)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image

from models.qwen_vlm import QwenVLMAnalyzer, VLMAnalysisOutput
from models.types import DetectionOutput, SegmentationOutput, SegmentationResult

logger = logging.getLogger(__name__)


@dataclass
class DamageInstance:
    """All information about a single detected damage region."""

    box: tuple
    detection_score: float
    detection_phrase: str
    mask: np.ndarray
    mask_score: float
    mask_area: int
    mask_fraction: float
    damage_type: str = "unknown"
    location: str = ""
    severity: str = "unknown"
    vlm_confidence: float = 0.0
    description: str = ""


@dataclass
class PipelineResult:
    """Complete output from a single pipeline run."""

    image_path: str = ""
    image_width: int = 0
    image_height: int = 0
    damage_instances: List[DamageInstance] = field(default_factory=list)
    overall_severity: str = "none"
    full_image_summary: str = ""
    repair_urgency: str = "can wait"
    detection_time_s: float = 0.0
    segmentation_time_s: float = 0.0
    vlm_time_s: float = 0.0
    detection_output: Optional[DetectionOutput] = None
    segmentation_output: Optional[SegmentationOutput] = None
    vlm_output: Optional[VLMAnalysisOutput] = None

    @property
    def num_damage_regions(self) -> int:
        return len(self.damage_instances)

    @property
    def is_damaged(self) -> bool:
        return self.num_damage_regions > 0 and self.overall_severity != "none"

    def to_report(self) -> str:
        """Human-readable damage report."""
        lines = [
            "=" * 60,
            "  VEHICLE DAMAGE ASSESSMENT REPORT",
            "=" * 60,
            f"  Image         : {self.image_path}",
            f"  Dimensions    : {self.image_width} x {self.image_height}",
            f"  Damage Regions: {self.num_damage_regions}",
            f"  Overall Sev.  : {self.overall_severity.upper()}",
            f"  Repair Urgency: {self.repair_urgency}",
            "",
            "  DETECTED DAMAGE REGIONS",
            "-" * 60,
        ]
        for index, damage in enumerate(self.damage_instances, start=1):
            lines += [
                f"  [{index}] Damage Type : {damage.damage_type}",
                f"      Location   : {damage.location}",
                f"      Severity   : {damage.severity}",
                f"      Det. Score : {damage.detection_score:.2f}  |  Seg. Score : {damage.mask_score:.2f}",
                f"      Mask Area  : {damage.mask_area} px ({damage.mask_fraction * 100:.2f}% of image)",
                f"      BBox       : ({damage.box[0]:.0f}, {damage.box[1]:.0f}, {damage.box[2]:.0f}, {damage.box[3]:.0f})",
                f"      Description: {damage.description}",
                "",
            ]
        if self.full_image_summary:
            lines += [
                "  OVERALL ASSESSMENT",
                "-" * 60,
                f"  {self.full_image_summary}",
                "",
            ]
        lines += [
            "  PROCESSING TIMES",
            "-" * 60,
            f"  Detection    : {self.detection_time_s:.2f}s",
            f"  Segmentation : {self.segmentation_time_s:.2f}s",
            f"  VLM Analysis : {self.vlm_time_s:.2f}s",
            "=" * 60,
        ]
        return "\n".join(lines)

    def save_visualisation(self, output_path: Union[str, Path]) -> Path:
        """Save the annotated image to *output_path*."""
        from utils.visualization import draw_results

        vis = draw_results(image_path=self.image_path, pipeline_result=self)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        vis.save(str(out))
        logger.info("Saved visualisation: %s", out)
        return out


class DamagePipeline:
    """End-to-end vehicle damage pipeline: YOLOv11-seg -> optional VLM analysis."""

    def __init__(
        self,
        detector=None,
        analyser: Optional[QwenVLMAnalyzer] = None,
        yolo_weights=None,
        conf_threshold: float = 0.25,
        min_mask_fraction: float = 1e-5,
        run_vlm: bool = True,
        box_threshold: float = 0.25,
        yolo_iou_threshold: float = 0.45,
        yolo_imgsz: int = 640,
        yolo_device: Optional[str] = None,
        vlm_model_id: Optional[str] = None,
        vlm_dtype=None,
        vlm_max_new_tokens: int = 512,
    ) -> None:
        from models.yolo_detector import YOLODetector

        resolved_conf_threshold = conf_threshold if box_threshold == 0.25 else box_threshold
        self.detector = detector or YOLODetector(
            weights=yolo_weights,
            conf_threshold=resolved_conf_threshold,
            iou_threshold=yolo_iou_threshold,
            device=yolo_device,
            imgsz=yolo_imgsz,
        )
        self.analyser = analyser or (
            QwenVLMAnalyzer(
                model_id=vlm_model_id or QwenVLMAnalyzer.DEFAULT_MODEL_ID,
                dtype=vlm_dtype,
                max_new_tokens=vlm_max_new_tokens,
            )
            if run_vlm
            else None
        )
        self.min_mask_fraction = min_mask_fraction
        self.run_vlm = run_vlm and self.analyser is not None

    def run(self, image_source: Union[str, Path, Image.Image]) -> PipelineResult:
        """Run the full pipeline on a single image."""
        if isinstance(image_source, (str, Path)):
            image_path = str(image_source)
            image = Image.open(image_path).convert("RGB")
        else:
            image = image_source.convert("RGB")
            image_path = "<PIL Image>"

        width, height = image.size
        result = PipelineResult(
            image_path=image_path,
            image_width=width,
            image_height=height,
        )

        logger.info("[1/3] Running YOLOv11-seg detection...")
        start = time.perf_counter()
        detection_out = self.detector.detect(image)
        result.detection_time_s = time.perf_counter() - start
        result.detection_output = detection_out
        logger.info(
            "Detected %d candidate region(s) in %.2fs",
            len(detection_out),
            result.detection_time_s,
        )

        if len(detection_out) == 0:
            logger.info("No damage regions detected.")
            result.overall_severity = "none"
            result.full_image_summary = "No damage regions detected."
            return result

        logger.info("[2/3] Packaging YOLO masks...")
        start = time.perf_counter()
        seg_results = []
        for detection in detection_out.detections:
            mask = detection.mask if detection.mask is not None else np.zeros((height, width), dtype=np.uint8)
            seg_results.append(
                SegmentationResult(
                    mask=mask,
                    score=detection.score,
                    box=detection.box,
                    phrase=detection.phrase,
                )
            )
        seg_out = SegmentationOutput(results=seg_results, image_width=width, image_height=height)
        result.segmentation_time_s = time.perf_counter() - start
        result.segmentation_output = seg_out
        logger.info("Prepared %d mask(s) in %.4fs", len(seg_out), result.segmentation_time_s)

        total_pixels = width * height
        valid_region_indices = []
        for index, seg_result in enumerate(seg_out.results):
            mask_fraction = seg_result.mask_area / total_pixels if total_pixels > 0 else 0.0
            if mask_fraction >= self.min_mask_fraction:
                valid_region_indices.append(index)

        region_analysis_by_index = {}
        vlm_output: Optional[VLMAnalysisOutput] = None
        if self.run_vlm and valid_region_indices:
            logger.info("[3/3] Running Qwen2.5-VL on %d crop(s)...", len(valid_region_indices))
            start = time.perf_counter()
            try:
                for det_index in valid_region_indices:
                    seg_result = seg_out.results[det_index]
                    phrase = detection_out.detections[det_index].phrase if det_index < len(detection_out.detections) else ""
                    analysis = self.analyser.analyse_region(
                        image=image,
                        mask=seg_result.mask,
                        box=seg_result.box,
                        phrase=phrase,
                    )
                    region_analysis_by_index[det_index] = analysis

                from models.qwen_vlm import VLMAnalysisOutput as _VLMOutput

                vlm_output = _VLMOutput(
                    region_analyses=[region_analysis_by_index[index] for index in valid_region_indices],
                    full_image_analysis=None,
                )
                result.vlm_output = vlm_output
                logger.info("VLM crop analysis complete in %.2fs", time.perf_counter() - start)
            except Exception as exc:
                # The VLM is an optional enrichment layer on top of YOLO. If it
                # cannot load or generate (missing transformers, no model cache,
                # remote endpoint down), keep the detections rather than failing
                # the whole run. Dropping the analyser stops every later call
                # from paying the same failure again; callers that gate on
                # `analyser is not None` see the VLM as unavailable.
                logger.warning(
                    "VLM analysis unavailable (%s: %s); continuing with detector output only.",
                    type(exc).__name__,
                    exc,
                )
                region_analysis_by_index.clear()
                vlm_output = None
                self.analyser = None
                self.run_vlm = False
            result.vlm_time_s = time.perf_counter() - start

        for index, seg_result in enumerate(seg_out.results):
            det_result = detection_out.detections[index] if index < len(detection_out.detections) else None
            mask_fraction = seg_result.mask_area / total_pixels if total_pixels > 0 else 0.0
            if mask_fraction < self.min_mask_fraction:
                continue

            vlm_region = region_analysis_by_index.get(index) if vlm_output else None
            damage_type = det_result.phrase if det_result else "unknown"

            result.damage_instances.append(
                DamageInstance(
                    box=seg_result.box,
                    detection_score=det_result.score if det_result else 0.0,
                    detection_phrase=damage_type,
                    mask=seg_result.mask,
                    mask_score=seg_result.score,
                    mask_area=seg_result.mask_area,
                    mask_fraction=mask_fraction,
                    damage_type=damage_type,
                    location=vlm_region.location if vlm_region else "",
                    severity=vlm_region.severity if vlm_region else "unknown",
                    vlm_confidence=vlm_region.confidence if vlm_region else 0.0,
                    description=vlm_region.description if vlm_region else "",
                )
            )

        if result.damage_instances:
            severity_rank = {"minor": 1, "moderate": 2, "severe": 3, "unknown": 0}
            worst = max(result.damage_instances, key=lambda damage: severity_rank.get(damage.severity, 0))
            # Only the VLM judges severity. Without it, say so instead of guessing.
            result.overall_severity = worst.severity
            result.full_image_summary = f"{len(result.damage_instances)} damage region(s) detected."
            result.repair_urgency = (
                "immediate"
                if result.overall_severity == "severe"
                else "soon"
                if result.overall_severity == "moderate"
                else "can wait"
                if result.overall_severity == "minor"
                else "needs assessment"
            )
        else:
            result.overall_severity = "none"
            result.full_image_summary = "No damage regions detected."

        return result

    def run_batch(self, image_sources: List[Union[str, Path, Image.Image]]) -> List[PipelineResult]:
        """Run the pipeline on a list of images."""
        results = []
        for index, source in enumerate(image_sources, start=1):
            logger.info("Processing image %d / %d", index, len(image_sources))
            results.append(self.run(source))
        return results
