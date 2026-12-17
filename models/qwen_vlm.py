import base64
import io
import json
import logging
import os
import re
import urllib.request

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a vehicle damage assessor. Return compact, accurate JSON only."

REGION_PROMPT = """This is a cropped vehicle damage region highlighted with a red mask. Return JSON only in this exact shape:
{
  "location": "<short car-part description>",
  "severity": "<minor | moderate | severe>",
  "confidence": <0.0 to 1.0>,
  "description": "<very short description, max 12 words>"
}
Keep the response under 35 tokens."""

CROP_PADDING = 20  # pixels around the damage box
MAX_CROP_SIDE = 384  # bigger crops are shrunk to keep inference fast


class QwenVLMAnalyzer:
    """
    Asks Qwen2.5-VL about the severity and location of one damaged region.

    Uses a remote OpenAI-compatible API if VLM_API_BASE_URL and VLM_API_KEY are
    set, otherwise loads the model locally on first use.
    """

    def __init__(self, model_id="Qwen/Qwen2.5-VL-3B-Instruct", dtype="bfloat16", max_new_tokens=96):
        self.model_id = model_id
        self.dtype = getattr(torch, dtype)
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None

        self.api_url = os.getenv("VLM_API_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("VLM_API_KEY", "")
        self.api_model = os.getenv("VLM_API_MODEL") or model_id

    def analyse_region(self, image, damage):
        """Return a dict with location, severity, confidence and description."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": self._highlighted_crop(image, damage)},
                    {
                        "type": "text",
                        "text": f'{REGION_PROMPT} The detected region is described as "{damage.damage_type}".',
                    },
                ],
            },
        ]

        if self.api_url and self.api_key:
            reply = self._generate_remote(messages)
        else:
            self._load()
            reply = self._generate(messages)
        return parse_reply(reply)

    def _highlighted_crop(self, image, damage):
        """Crop around the damage and tint the damaged pixels red."""
        x1, y1, x2, y2 = [int(v) for v in damage.box]
        x1 = max(0, x1 - CROP_PADDING)
        y1 = max(0, y1 - CROP_PADDING)
        x2 = min(image.width, x2 + CROP_PADDING)
        y2 = min(image.height, y2 + CROP_PADDING)

        crop = image.crop((x1, y1, x2, y2))
        opacity = damage.mask[y1:y2, x1:x2].astype(np.uint8) * 102  # 40% of 255
        crop.paste((255, 0, 0), (0, 0), Image.fromarray(opacity))

        scale = MAX_CROP_SIDE / max(crop.size)
        if scale < 1:
            size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
            crop = crop.resize(size, Image.Resampling.LANCZOS)
        return crop

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        logger.info("Loading %s", self.model_id)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=self.dtype, device_map="auto"
        )
        self.model.eval()

    def _generate(self, messages):
        """Run the local model."""
        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        inputs = inputs.to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)

        # The output repeats the prompt, so keep only the new tokens.
        new_tokens = output[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    def _generate_remote(self, messages):
        """Call the remote API. Returns "" if the call fails."""
        system, user = messages
        crop, prompt = user["content"]

        buffer = io.BytesIO()
        crop["image"].save(buffer, format="JPEG", quality=90)
        image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()

        body = {
            "model": self.api_model,
            "messages": [
                system,
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}}, prompt]},
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self.api_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)["choices"][0]["message"]["content"]
        except Exception as e:
            logger.warning("Remote VLM call failed: %s", e)
            return ""


def parse_reply(text):
    """Pull the JSON out of the model's reply, using defaults for anything invalid."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        data = {}

    severity = str(data.get("severity")).strip().lower()
    if severity not in ("minor", "moderate", "severe"):
        severity = "unknown"

    try:
        confidence = float(data.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "location": str(data.get("location") or ""),
        "severity": severity,
        "confidence": min(max(0.0, confidence), 1.0),
        "description": str(data.get("description") or ""),
    }
