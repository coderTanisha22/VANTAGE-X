"""
Pipeline package for the YOLOv11-seg + Qwen vehicle damage workflow.
"""

from .damage_pipeline import DamagePipeline, PipelineResult

__all__ = ["DamagePipeline", "PipelineResult"]
