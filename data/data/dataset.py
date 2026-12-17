import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F_torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms import functional as F


VEHIDE_CLASSES = [
    "dent",           # label 1
    "scratch",        # label 2  (VIA: "paint scratch")
    "broken glass",   # label 3
    "lost parts",     # label 4
    "punctured",      # label 5  (VIA: "hole")
    "torn",           # label 6
    "broken lights",  # label 7  (VIA: "broken lamp")
]


class VehiDEDataset(Dataset):
    """
    COCO-format dataset for VehiDE instance segmentation.

    Instance segmentation targets contain one entry per object instance:
    - boxes: [N, 4] in xyxy format
    - labels: [N] class IDs (1..K)
    - masks: [N, H, W] binary masks

    Masks are kept aligned to the transformed image resolution so that
    detection and segmentation models receive consistent spatial references.
    """

    def __init__(
        self,
        dataset_root: str,
        split: str,
        annotation_file: str,
        transforms=None,
    ) -> None:
        super().__init__()
        self.dataset_root = dataset_root
        self.split = split
        self.images_dir = os.path.join(dataset_root, split)
        self.coco = COCO(os.path.join(dataset_root, annotation_file))
        self.transforms = transforms

        self.image_ids = sorted(self.coco.getImgIds())

        self.cat_id_to_label, self.label_to_cat_id = self._build_category_mappings()

    @staticmethod
    def _normalize_name(name: str) -> str:
        return " ".join(name.lower().replace("_", " ").replace("-", " ").strip().split())

    def _build_category_mappings(self) -> Tuple[Dict[int, int], Dict[int, int]]:
        cats = self.coco.loadCats(self.coco.getCatIds())
        cat_name_to_id = {self._normalize_name(cat["name"]): cat["id"] for cat in cats}

        cat_id_to_label: Dict[int, int] = {}
        label_to_cat_id: Dict[int, int] = {}

        for label, class_name in enumerate(VEHIDE_CLASSES, start=1):
            key = self._normalize_name(class_name)
            if key in cat_name_to_id:
                cat_id = cat_name_to_id[key]
                cat_id_to_label[cat_id] = label
                label_to_cat_id[label] = cat_id

        if len(cat_id_to_label) == 0:
            # Fallback for annotation files with unexpected category naming.
            sorted_cat_ids = sorted(self.coco.getCatIds())
            for label, cat_id in enumerate(sorted_cat_ids[: len(VEHIDE_CLASSES)], start=1):
                cat_id_to_label[cat_id] = label
                label_to_cat_id[label] = cat_id

        return cat_id_to_label, label_to_cat_id

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.images_dir, image_info["file_name"])

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            # Corrupted or unreadable image — fall back to a random valid sample.
            fallback_index = random.randint(0, len(self) - 1)
            return self[fallback_index]
        width, height = image.size

        ann_ids = self.coco.getAnnIds(imgIds=image_id, iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        boxes: List[List[float]] = []
        labels: List[int] = []
        masks: List[np.ndarray] = []
        areas: List[float] = []
        iscrowd: List[int] = []

        for ann in anns:
            cat_id = ann.get("category_id")
            if cat_id not in self.cat_id_to_label:
                continue

            bbox = ann.get("bbox", None)
            if bbox is None or len(bbox) != 4:
                continue

            x, y, w, h = bbox
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width), x + max(0.0, w))
            y2 = min(float(height), y + max(0.0, h))

            if x2 <= x1 or y2 <= y1:
                continue

            mask = self.coco.annToMask(ann).astype(np.uint8)
            if mask.sum() == 0:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_label[cat_id])
            masks.append(mask)
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if len(boxes) == 0:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, height, width), dtype=torch.uint8),
                "image_id": torch.tensor([image_id], dtype=torch.int64),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.int64),
            }
        else:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "masks": torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8),
                "image_id": torch.tensor([image_id], dtype=torch.int64),
                "area": torch.tensor(areas, dtype=torch.float32),
                "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
            }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target=None):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ResizeShortestSide:
    def __init__(self, short_side: int = 800, max_size: int = 1333):
        self.short_side = short_side
        self.max_size = max_size

    def __call__(self, image, target=None):
        if isinstance(image, torch.Tensor):
            _, h, w = image.shape
        else:
            w, h = image.size

        min_size = min(h, w)
        max_size = max(h, w)
        scale = self.short_side / float(min_size)
        if max_size * scale > self.max_size:
            scale = self.max_size / float(max_size)

        new_h = int(round(h * scale))
        new_w = int(round(w * scale))

        image = F.resize(image, [new_h, new_w])

        if target is None:
            return image, target

        if target["boxes"].numel() > 0:
            boxes = target["boxes"].clone()
            scale_x = new_w / w
            scale_y = new_h / h
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
            target["boxes"] = boxes
            if target["area"].numel() > 0:
                target["area"] = target["area"] * (scale_x * scale_y)

        masks = target["masks"]
        if masks.numel() > 0:
            masks = masks.unsqueeze(1).float()
            masks = F_torch.interpolate(masks, size=(new_h, new_w), mode="nearest")
            target["masks"] = masks.squeeze(1).to(torch.uint8)
        else:
            target["masks"] = torch.zeros((0, new_h, new_w), dtype=torch.uint8)

        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, image, target=None):
        if random.random() >= self.prob:
            return image, target

        image = F.hflip(image)

        if target is None:
            return image, target

        if isinstance(image, torch.Tensor):
            _, _, width = image.shape
        else:
            width, _ = image.size

        if target["boxes"].numel() > 0:
            boxes = target["boxes"].clone()
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = width - x2
            boxes[:, 2] = width - x1
            target["boxes"] = boxes

        if target["masks"].numel() > 0:
            target["masks"] = torch.flip(target["masks"], dims=[2])

        return image, target


class ToTensor:
    def __call__(self, image, target=None):
        image = F.to_tensor(image)
        return image, target


class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target=None):
        image = F.normalize(image, mean=self.mean, std=self.std)
        return image, target


def build_transforms(
    train: bool = True,
    short_side: int = 800,
    max_size: int = 1333,
    normalize: bool = True,
):
    transforms = [ResizeShortestSide(short_side=short_side, max_size=max_size)]
    if train:
        transforms.append(RandomHorizontalFlip(prob=0.5))
    transforms.append(ToTensor())
    # The pipeline evaluation path reconstructs a PIL image from this tensor and
    # feeds it to YOLO (which does its own preprocessing), so ImageNet
    # normalization must be disabled there or the detector sees distorted colours.
    if normalize:
        transforms.append(
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )
    return Compose(transforms)
