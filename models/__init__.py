"""
Models package for VANTAGE-X.

Exposes:
  YOLODetector     – fine-tuned YOLOv11-seg detector + segmentor
  QwenVLMAnalyzer  – semantic damage classification & explanation
"""

from .yolo_detector import YOLODetector
from .qwen_vlm import QwenVLMAnalyzer

__all__ = ["YOLODetector", "QwenVLMAnalyzer"]
