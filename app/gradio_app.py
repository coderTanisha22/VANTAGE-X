"""Gradio demo. Start it with: python main.py gradio"""

import json
import tempfile
from pathlib import Path

import gradio as gr

from pipeline.damage_pipeline import build_pipeline
from utils.report import generate_report, markdown_report, text_report
from utils.visualization import draw_results

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "data" / "test"


def build_ui(cfg):
    pipeline = build_pipeline(cfg)

    def predict(image, conf, use_vlm):
        if image is None:
            raise gr.Error("Please upload an image first.")
        result = pipeline.run(image, conf=conf, use_vlm=use_vlm)

        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(markdown_report(result))
        return draw_results(image, result), text_report(result), json.dumps(generate_report(result), indent=2), f.name

    with gr.Blocks(title="VANTAGE-X") as demo:
        gr.Markdown("# VANTAGE-X\nYOLOv11-seg finds the damage. Qwen2.5-VL can describe its severity and location.")

        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Vehicle image", type="pil", sources=["upload", "clipboard"])
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
                use_vlm = gr.Checkbox(value=True, label="Use Qwen2.5-VL")
                button = gr.Button("Analyze Damage", variant="primary")
                samples = [str(p) for p in sorted(SAMPLES_DIR.glob("*.jpg"))[:5]]
                if samples:
                    gr.Examples(samples, inputs=image)

            with gr.Column():
                annotated = gr.Image(label="Result", type="pil")
                with gr.Tab("Report"):
                    report = gr.Textbox(lines=25, show_label=False)
                with gr.Tab("JSON"):
                    report_json = gr.Code(language="json")
                download = gr.File(label="Markdown report")

        button.click(predict, [image, conf, use_vlm], [annotated, report, report_json, download])
    return demo
