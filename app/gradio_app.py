"""
Gradio web UI for VANTAGE-X.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)

_pipeline = None


def _load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load app/runtime config for direct Gradio launches."""
    try:
        with open(Path(__file__).resolve().parents[1] / config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}
    except Exception:
        return {}


def _get_pipeline(conf_threshold: float = 0.25, run_vlm: bool = True):
    """Return a cached DamagePipeline instance and update lightweight settings."""
    global _pipeline

    cfg = _load_config()
    qwen_cfg = cfg.get("qwen_vlm", {})
    yolo_cfg = cfg.get("yolo", {})

    if _pipeline is None:
        from pipeline import DamagePipeline

        _pipeline = DamagePipeline(
            yolo_weights=yolo_cfg.get("weights"),
            conf_threshold=conf_threshold,
            yolo_iou_threshold=yolo_cfg.get("iou_threshold", 0.45),
            yolo_imgsz=yolo_cfg.get("imgsz", 640),
            run_vlm=run_vlm,
            vlm_model_id=qwen_cfg.get("model_id"),
            vlm_dtype=qwen_cfg.get("dtype"),
            vlm_max_new_tokens=qwen_cfg.get("max_new_tokens", 512),
        )
        return _pipeline

    _pipeline.detector.conf_threshold = conf_threshold

    if run_vlm and _pipeline.analyser is None:
        from models.qwen_vlm import QwenVLMAnalyzer

        _pipeline.analyser = QwenVLMAnalyzer(
            model_id=qwen_cfg.get("model_id", QwenVLMAnalyzer.DEFAULT_MODEL_ID),
            dtype=qwen_cfg.get("dtype"),
            max_new_tokens=qwen_cfg.get("max_new_tokens", 512),
        )

    _pipeline.run_vlm = bool(run_vlm and _pipeline.analyser is not None)
    return _pipeline


def predict(image, conf_threshold: float, run_vlm: bool) -> Tuple:
    """Main prediction function wired to the Gradio interface."""
    if image is None:
        return None, "No image provided.", "{}", None

    try:
        from PIL import Image as PILImage

        from utils.report import _report_to_markdown, generate_report
        from utils.visualization import draw_results

        pipeline = _get_pipeline(conf_threshold=conf_threshold, run_vlm=run_vlm)

        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image).convert("RGB")

        result = pipeline.run(image)
        annotated = draw_results(image_path=image, pipeline_result=result)
        report_txt = result.to_report()
        report_dict = generate_report(result)
        report_json = json.dumps(report_dict, indent=2)

        tmp = tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w", encoding="utf-8")
        tmp.write(_report_to_markdown(report_dict))
        tmp.close()

        return annotated, report_txt, report_json, tmp.name
    except Exception as exc:
        logger.exception("Pipeline error: %s", exc)
        return None, f"Error: {exc}", "{}", None


def build_ui():
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install gradio: pip install gradio>=4.20") from exc

    samples_dir = Path(__file__).resolve().parents[1] / "data" / "data" / "test"
    sample_images = []
    if samples_dir.exists():
        sample_images = sorted(samples_dir.glob("*.jpg"))[:5] + sorted(samples_dir.glob("*.png"))[:5]
        sample_images = [str(path) for path in sample_images]

    theme = gr.themes.Soft()
    css = ".gradio-container { max-width: 1280px !important; }"

    with gr.Blocks(title="VANTAGE-X", theme=theme, css=css) as demo:
        gr.Markdown(
            """
# VANTAGE-X
YOLOv11-seg locates damage regions and Qwen2.5-VL can optionally describe their severity and location.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Vehicle Image",
                    type="pil",
                    sources=["upload", "clipboard"],
                )

                with gr.Accordion("Detection Settings", open=False):
                    box_thresh = gr.Slider(
                        0.05,
                        0.95,
                        value=0.25,
                        step=0.05,
                        label="YOLO Confidence Threshold",
                    )
                    vlm_toggle = gr.Checkbox(
                        label="Run Qwen2.5-VL Analysis",
                        value=True,
                    )

                run_btn = gr.Button("Analyze Damage", variant="primary", size="lg")

                if sample_images:
                    gr.Examples(
                        examples=sample_images,
                        inputs=image_input,
                        label="Sample Images",
                    )

            with gr.Column(scale=1):
                annotated_output = gr.Image(label="Damage Detection Result", type="pil")

                with gr.Tabs():
                    with gr.TabItem("Report"):
                        report_txt_output = gr.Textbox(
                            label="Damage Assessment Report",
                            lines=25,
                            interactive=False,
                        )
                    with gr.TabItem("JSON"):
                        report_json_output = gr.Code(
                            label="Structured JSON Report",
                            language="json",
                            lines=25,
                        )

                download_btn = gr.File(label="Download Markdown Report", visible=True)

        run_btn.click(
            fn=predict,
            inputs=[image_input, box_thresh, vlm_toggle],
            outputs=[annotated_output, report_txt_output, report_json_output, download_btn],
        )

        gr.Markdown(
            """
How it works:
1. YOLOv11-seg detects and segments damage regions in a single pass.
2. Qwen2.5-VL can optionally analyse each crop for severity and short descriptions.
            """
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the VANTAGE-X Gradio app")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--no-vlm", action="store_true", help="Disable VLM for faster startup")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logger.info("Pre-loading pipeline...")
    _get_pipeline(run_vlm=not args.no_vlm)

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True,
    )
