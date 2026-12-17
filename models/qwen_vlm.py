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
import json
import logging
import math
import os
import urllib.request
from dataclasses import dataclass, field, fields
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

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


# Values the model may return for enumerated fields; anything else is rejected.
_ALLOWED_VALUES = {
    "severity": {"minor", "moderate", "severe"},
    "overall_severity": {"minor", "moderate", "severe", "none"},
    "repair_urgency": {"immediate", "soon", "can wait"},
}


def _clean_field(name: str, value, default):
    """Coerce one model-supplied value to its field's type, or return *default*."""
    if name in _ALLOWED_VALUES:
        text = str(value).strip().lower()
        return text if text in _ALLOWED_VALUES[name] else default
    if isinstance(default, float):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return min(1.0, max(0.0, number)) if math.isfinite(number) else default
    if isinstance(default, list):
        return value if isinstance(value, list) else default
    return default if value is None else str(value)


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

        # --- Remote API mode (for CPU-only / free hosting) ---------------
        # If these env vars are set, VLM reasoning is delegated to an external
        # OpenAI-compatible endpoint (OpenRouter, DashScope, Together, a local
        # vLLM/Ollama server, ...) instead of loading the ~7 GB model locally.
        #   VLM_API_BASE_URL  e.g. https://openrouter.ai/api/v1
        #   VLM_API_KEY       the provider API key
        #   VLM_API_MODEL     provider model name (falls back to model_id)
        self.api_base_url = os.getenv("VLM_API_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("VLM_API_KEY", "")
        self.api_model = os.getenv("VLM_API_MODEL", "") or model_id
        self.use_api = bool(self.api_base_url and self.api_key)
        if self.use_api:
            logger.info(
                "QwenVLMAnalyzer using remote API: %s (model=%s)",
                self.api_base_url,
                self.api_model,
            )

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self.use_api:
            return  # Remote mode: nothing to load locally.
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
        """Tint exactly the masked pixels red (mask must match the image size)."""
        opacity = Image.fromarray((mask > 0).astype(np.uint8) * int(255 * alpha))
        result = image.convert("RGB")
        result.paste((255, 0, 0), (0, 0), opacity)
        return result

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
        if self.use_api:
            return self._generate_remote(messages)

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

    def _generate_remote(self, messages: list) -> str:
        """Send the chat messages to an OpenAI-compatible vision endpoint.

        Converts the internal message format (which carries PIL images) into the
        OpenAI chat-completions schema with base64 data-URL images, then POSTs to
        ``{VLM_API_BASE_URL}/chat/completions``. Any network/auth/quota error is
        swallowed and returns an empty string so the caller degrades to defaults.
        """
        oai_messages = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                oai_messages.append({"role": message["role"], "content": content})
                continue

            parts = []
            for chunk in content:
                if chunk.get("type") == "image":
                    b64 = self._pil_to_base64(chunk["image"])
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )
                elif chunk.get("type") == "text":
                    parts.append({"type": "text", "text": chunk["text"]})
            oai_messages.append({"role": message["role"], "content": parts})

        payload = json.dumps(
            {
                "model": self.api_model,
                "messages": oai_messages,
                "max_tokens": self.max_new_tokens,
                "temperature": 0,
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            f"{self.api_base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except Exception as exc:  # network / auth / quota — degrade gracefully
            logger.warning("Remote VLM call failed: %s", exc)
            return ""

    @staticmethod
    def _parse_json_response(text: str, target_cls):
        """
        Try to parse a JSON block from the model response.
        Falls back to a default instance of target_cls on failure.
        """
        import re

        text = text or ""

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
        for f in fields(instance):
            if f.name in data and f.name != "raw_response":
                default = getattr(instance, f.name)
                setattr(instance, f.name, _clean_field(f.name, data[f.name], default))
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
