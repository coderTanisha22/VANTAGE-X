"""
Shared data structures for detection and segmentation outputs.

The current project uses YOLOv11-seg for both detection and instance masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class DetectionResult:
    """Single YOLOv11-seg detection."""

    box: Tuple[float, float, float, float]
    score: float
    label: int
    phrase: str
    mask: Optional[np.ndarray] = None

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def as_xyxy(self) -> List[float]:
        return list(self.box)

    def as_xywh(self) -> List[float]:
        x1, y1, x2, y2 = self.box
        return [x1, y1, x2 - x1, y2 - y1]


@dataclass
class DetectionOutput:
    detections: List[DetectionResult] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def __len__(self) -> int:
        return len(self.detections)

    def boxes_xyxy(self) -> List[List[float]]:
        return [d.as_xyxy() for d in self.detections]

    def scores(self) -> List[float]:
        return [d.score for d in self.detections]

    def phrases(self) -> List[str]:
        return [d.phrase for d in self.detections]


@dataclass
class SegmentationResult:
    """Segmentation output for a single detected region."""

    mask: np.ndarray
    score: float
    box: Tuple[float, float, float, float]
    phrase: str = ""

    @property
    def mask_area(self) -> int:
        return int(self.mask.sum())

    @property
    def mask_fraction(self) -> float:
        h, w = self.mask.shape
        total = h * w
        return self.mask_area / total if total > 0 else 0.0


@dataclass
class SegmentationOutput:
    results: List[SegmentationResult] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def __len__(self) -> int:
        return len(self.results)

    def masks(self) -> List[np.ndarray]:
        return [r.mask for r in self.results]

    def combined_mask(self) -> np.ndarray:
        """Union of all instance masks as a single binary array."""
        if not self.results:
            return np.zeros((self.image_height, self.image_width), dtype=np.uint8)
        combined = np.zeros_like(self.results[0].mask, dtype=np.uint8)
        for result in self.results:
            combined = np.maximum(combined, result.mask.astype(np.uint8))
        return combined
