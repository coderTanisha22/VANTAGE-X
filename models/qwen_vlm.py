"""
Qwen2.5-VL wrapper for semantic damage classification and explanation.

After YOLOv11-seg produces pixel-level masks, this module:
  1. Crops each damage region from the original image.
  2. Feeds each crop (plus the full image with mask overlay) to Qwen2.5-VL.
  3. Returns structured damage assessments per region.

Requires:
  pip install transformers>=4.45 accelerate qwen-vl-utils
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a vehicle damage assessor. "
    "Return compact, accurate JSON only."
)

REGION_PROMPT = (
    "This is a cropped vehicle damage region highlighted with a red mask. "
    "Return JSON only in this exact shape:\n"
    '{\n'
    '  "location": "<short car-part description>",\n'
    '  "severity": "<minor | moderate | severe>",\n'
    '  "confidence": <0.0 to 1.0>,\n'
    '  "description": "<very short description, max 12 words>"\n'
    '}\n'
    "Keep the response under 35 tokens."
)

FULL_IMAGE_PROMPT = (
    "Examine the full vehicle image and provide a complete damage assessment. "
    "List ALL visible damage regions in JSON format:\n"
    '{\n'
    '  "overall_severity": "<minor | moderate | severe | none>",\n'
    '  "damage_regions": [\n'
    '    {\n'
    '      "damage_type": "<type>",\n'
    '      "location": "<part of vehicle>",\n'
    '      "severity": "<minor | moderate | severe>"\n'
    '    }\n'
    '  ],\n'
    '  "repair_urgency": "<immediate | soon | can wait>",\n'
    '  "summary": "<two sentence overall assessment>"\n'
    '}'
)


def _resolve_dtype(dtype) -> torch.dtype:
    """Accept torch dtypes or config-friendly string names."""
    if isinstance(dtype, torch.dtype):
        return dtype

    if dtype is None:
        return torch.bfloat16

    if isinstance(dtype, str):
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(dtype.lower(), torch.bfloat16)

    return torch.bfloat16


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RegionAnalysis:
    """Semantic analysis for one damage region."""

    damage_type: str = "unknown"
    location: str = ""
    severity: str = "unknown"
    confidence: float = 0.0
    description: str = ""
    raw_response: str = ""


@dataclass
class FullImageAnalysis:
    """Holistic damage assessment for the complete vehicle image."""

    overall_severity: str = "none"
    damage_regions: List[dict] = field(default_factory=list)
    repair_urgency: str = "can wait"
    summary: str = ""
    raw_response: str = ""


@dataclass
class VLMAnalysisOutput:
    region_analyses: List[RegionAnalysis] = field(default_factory=list)
    full_image_analysis: Optional[FullImageAnalysis] = None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class QwenVLMAnalyzer:
    """
    Vision-Language reasoning using Qwen2.5-VL.

    Parameters
    ----------
    model_id : str
        Hugging Face model ID (default: Qwen/Qwen2.5-VL-7B-Instruct).
    device : str or None
        Target device.  Multi-GPU is handled via device_map='auto'.
    dtype : torch.dtype
        Model weight dtype.  Use bfloat16 for GPU efficiency.
    max_new_tokens : int
        Maximum tokens in the generated response.
    """

    DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        dtype: torch.dtype | str | None = torch.bfloat16,
        max_new_tokens: int = 512,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = _resolve_dtype(dtype)
        self.max_new_tokens = max_new_tokens

        self._model = None
        self._processor = None

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "transformers >= 4.45 is required for Qwen2.5-VL. "
                "Install: pip install 'transformers>=4.45' accelerate qwen-vl-utils"
            ) from e

        candidate_model_ids = [self.model_id]
        if self.model_id != self.DEFAULT_MODEL_ID:
            candidate_model_ids.append(self.DEFAULT_MODEL_ID)

        last_error = None
        for candidate_model_id in candidate_model_ids:
            try:
                logger.info("Loading Qwen2.5-VL: %s", candidate_model_id)
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    candidate_model_id,
                    torch_dtype=self.dtype,
                    device_map="auto",
                )
                processor = AutoProcessor.from_pretrained(candidate_model_id)
                model.eval()

                self._model = model
                self._processor = processor

                if candidate_model_id != self.model_id:
                    logger.warning(
                        "Falling back from %s to %s after load failure.",
                        self.model_id,
                        candidate_model_id,
                    )
                    self.model_id = candidate_model_id

                logger.info("Qwen2.5-VL loaded.")
                return
            except Exception as exc:  # pragma: no cover - depends on runtime/model hub state
                last_error = exc
                logger.warning(
                    "Failed to load Qwen2.5-VL model %s: %s",
                    candidate_model_id,
                    exc,
                )

        raise last_error

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pil_to_base64(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @staticmethod
    def _overlay_mask(image: Image.Image, mask: np.ndarray, alpha: float = 0.4) -> Image.Image:
        """Draw a semi-transparent red overlay on the masked region."""
        overlay = image.copy().convert("RGBA")
        red_layer = Image.new("RGBA", overlay.size, (255, 0, 0, 0))
        draw = ImageDraw.Draw(red_layer)
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, int(255 * alpha)))
        result = Image.alpha_composite(overlay, red_layer)
        return result.convert("RGB")

    @staticmethod
    def _crop_region(
        image: Image.Image,
        box: tuple,
        padding: int = 20,
    ) -> Image.Image:
        """Crop a padded region from the image."""
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.width, x2 + padding)
        y2 = min(image.height, y2 + padding)
        return image.crop((x1, y1, x2, y2))

    @staticmethod
    def _resize_for_vlm(image: Image.Image, max_side: int = 384) -> Image.Image:
        """Resize large crops to keep VLM inference cheaper on CPU."""
        w, h = image.size
        longest_side = max(w, h)
        if longest_side <= max_side:
            return image

        scale = max_side / float(longest_side)
        resized = (
            max(1, int(round(w * scale))),
            max(1, int(round(h * scale))),
        )
        return image.resize(resized, Image.Resampling.LANCZOS)

    def _generate(self, messages: list) -> str:
        """Run the Qwen2.5-VL model on a chat-format message list."""
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
        except ImportError:
            image_inputs = None
            video_inputs = None

        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        generated_ids_trimmed = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        return self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    @staticmethod
    def _parse_json_response(text: str, target_cls):
        """
        Try to parse a JSON block from the model response.
        Falls back to a default instance of target_cls on failure.
        """
        import json, re

        # Extract JSON block if wrapped in ```json ... ``` or plain braces
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            instance = target_cls()
            instance.raw_response = text
            return instance

        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            instance = target_cls()
            instance.raw_response = text
            return instance

        instance = target_cls()
        instance.raw_response = text
        for k, v in data.items():
            if hasattr(instance, k):
                setattr(instance, k, v)
        return instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse_region(
        self,
        image: Image.Image,
        mask: np.ndarray,
        box: tuple,
        phrase: str = "",
    ) -> RegionAnalysis:
        """
        Analyse a single damage region.

        Parameters
        ----------
        image  : full-resolution PIL Image (RGB)
        mask   : binary segmentation mask aligned to image (H, W)
        box    : (x1, y1, x2, y2) bounding box for cropping
        phrase : text label from detector (used as hint)

        Returns
        -------
        RegionAnalysis
        """
        self._load()

        crop = self._crop_region(image, box)
        crop_with_mask = self._overlay_mask(
            crop,
            mask[
                max(0, int(box[1]) - 20): int(box[3]) + 20,
                max(0, int(box[0]) - 20): int(box[2]) + 20,
            ] if mask is not None else np.zeros((crop.height, crop.width), dtype=np.uint8),
        )
        crop_with_mask = self._resize_for_vlm(crop_with_mask)

        hint = f' The detected region is described as "{phrase}".' if phrase else ""
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": crop_with_mask,
                    },
                    {
                        "type": "text",
                        "text": REGION_PROMPT + hint,
                    },
                ],
            },
        ]

        raw = self._generate(messages)
        return self._parse_json_response(raw, RegionAnalysis)

    def analyse_full_image(self, image: Image.Image) -> FullImageAnalysis:
        """
        Holistic damage assessment of the full vehicle image.

        Parameters
        ----------
        image : PIL Image (RGB)

        Returns
        -------
        FullImageAnalysis
        """
        self._load()

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {
                        "type": "text",
                        "text": FULL_IMAGE_PROMPT,
                    },
                ],
            },
        ]

        raw = self._generate(messages)
        return self._parse_json_response(raw, FullImageAnalysis)

    def analyse_all(
        self,
        image: Image.Image,
        segmentation_output,
        run_full_image: bool = True,
    ) -> VLMAnalysisOutput:
        """
        Analyse every segmented region and optionally the full image.

        Parameters
        ----------
        image               : full-resolution PIL Image (RGB)
        segmentation_output : SegmentationOutput from YOLOv11-seg masks
        run_full_image      : also perform holistic full-image analysis

        Returns
        -------
        VLMAnalysisOutput
        """
        region_analyses: List[RegionAnalysis] = []
        for seg_result in segmentation_output.results:
            analysis = self.analyse_region(
                image=image,
                mask=seg_result.mask,
                box=seg_result.box,
                phrase=seg_result.phrase,
            )
            region_analyses.append(analysis)

        full_analysis = None
        if run_full_image:
            full_analysis = self.analyse_full_image(image)

        return VLMAnalysisOutput(
            region_analyses=region_analyses,
            full_image_analysis=full_analysis,
        )
