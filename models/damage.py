from dataclasses import dataclass

import numpy as np

# Order matters: YOLO class id = index, COCO category id = index + 1
DAMAGE_CLASSES = [
    "dent",
    "scratch",
    "broken glass",
    "lost parts",
    "punctured",
    "torn",
    "broken lights",
]


@dataclass
class Damage:
    """One damaged region. YOLO fills the first four fields, Qwen the rest."""

    damage_type: str
    score: float
    box: tuple  # x1, y1, x2, y2 in pixels
    mask: np.ndarray  # same height and width as the image, 0 or 1

    location: str = ""
    severity: str = "unknown"
    description: str = ""
    vlm_confidence: float = 0.0

    @property
    def mask_area(self):
        return int(self.mask.sum())

    @property
    def mask_fraction(self):
        return self.mask_area / self.mask.size
