"""
CLI entry point for VANTAGE-X.

Sub-commands
------------
  run       Analyse one or more images through the full pipeline.
  batch     Process every image in a folder and save results.
  evaluate  Evaluate the pipeline against COCO-annotated ground-truth.
  app       Launch the FastAPI backend for the React frontend.
  gradio    Launch the legacy Gradio web interface.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

# Make sure the project root is on the Python path regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Helpers
# =============================================================================

def _load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config; fall back to an empty dict on failure."""
    try:
        import yaml

        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}
    except Exception:
        return {}


def _build_pipeline(args, cfg: dict):
    """Instantiate DamagePipeline from CLI args and config values."""
    from pipeline.damage_pipeline import DamagePipeline

    yolo_cfg = cfg.get("yolo", {})
    vlm_cfg = cfg.get("qwen_vlm", {})
    pipe_cfg = cfg.get("pipeline", {})

    conf_threshold = getattr(args, "conf_threshold", None)
    if conf_threshold is None:
        conf_threshold = getattr(args, "box_threshold", None)
    if conf_threshold is None:
        conf_threshold = yolo_cfg.get("conf_threshold", 0.25)

    run_vlm = not getattr(args, "no_vlm", False) and vlm_cfg.get("run_vlm", True)

    return DamagePipeline(
        yolo_weights=yolo_cfg.get("weights"),
        conf_threshold=conf_threshold,
        yolo_iou_threshold=yolo_cfg.get("iou_threshold", 0.45),
        yolo_imgsz=yolo_cfg.get("imgsz", 640),
        run_vlm=run_vlm,
        min_mask_fraction=pipe_cfg.get("min_mask_fraction", 1e-5),
        vlm_model_id=vlm_cfg.get("model_id"),
        vlm_dtype=vlm_cfg.get("dtype"),
        vlm_max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
    )


def _collect_images(pattern_or_path: str) -> list[Path]:
    """Expand a path, directory, or glob pattern into a sorted list of images."""
    path = Path(pattern_or_path)
    if path.is_dir():
        return sorted(
            image
            for extension in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
            for image in path.glob(extension)
        )
    if "*" in str(path) or "?" in str(path):
        return sorted(Path(match) for match in glob.glob(str(path)))
    if path.is_file():
        return [path]

    logger.error("Image path not found: %s", pattern_or_path)
    return []


# =============================================================================
# Sub-command: run
# =============================================================================

def cmd_run(args, cfg: dict) -> None:
    """Analyse one or more images and save annotated outputs and reports."""
    from utils.report import save_report
    from utils.visualization import draw_results

    image_paths = _collect_images(args.image)
    if not image_paths:
        logger.error("No images found matching: %s", args.image)
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = _build_pipeline(args, cfg)
    logger.info("Processing %d image(s)...", len(image_paths))

    for img_path in image_paths:
        logger.info("--- %s", img_path.name)

        result = pipeline.run(img_path)
        stem = img_path.stem

        vis = draw_results(image_path=img_path, pipeline_result=result)
        vis_path = output_dir / f"{stem}_annotated.jpg"
        vis.save(str(vis_path))

        txt_path = output_dir / f"{stem}_report.txt"
        txt_path.write_text(result.to_report(), encoding="utf-8")

        json_path = output_dir / f"{stem}_report.json"
        save_report(result, json_path, fmt="json")

        md_path = output_dir / f"{stem}_report.md"
        save_report(result, md_path, fmt="markdown")

        print(result.to_report())
        logger.info(
            "Saved -> %s | %s | %s | %s",
            vis_path.name,
            txt_path.name,
            json_path.name,
            md_path.name,
        )


# =============================================================================
# Sub-command: batch
# =============================================================================

def cmd_batch(args, cfg: dict) -> None:
    """Batch-process every image in a folder and save a summary JSON file."""
    from utils.report import generate_report, save_report
    from utils.visualization import draw_results

    image_paths = _collect_images(args.folder)
    if not image_paths:
        logger.error("No images found in: %s", args.folder)
        sys.exit(1)

    output_dir = Path(args.output)
    vis_dir = output_dir / "annotated"
    report_dir = output_dir / "reports"
    vis_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    pipeline = _build_pipeline(args, cfg)
    logger.info("Batch processing %d images...", len(image_paths))

    all_reports = []
    for index, img_path in enumerate(image_paths, start=1):
        logger.info("[%d/%d] %s", index, len(image_paths), img_path.name)
        try:
            result = pipeline.run(img_path)
            stem = img_path.stem

            vis = draw_results(image_path=img_path, pipeline_result=result)
            vis.save(str(vis_dir / f"{stem}_annotated.jpg"))
            save_report(result, report_dir / f"{stem}_report.md", fmt="markdown")

            report_dict = generate_report(result)
            all_reports.append({"file": img_path.name, **report_dict})
        except Exception as exc:
            logger.warning("Skipping %s: %s", img_path.name, exc)
            all_reports.append({"file": img_path.name, "error": str(exc)})

    summary_path = output_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    logger.info("Batch complete. Summary -> %s", summary_path)


# =============================================================================
# Sub-command: evaluate
# =============================================================================

def cmd_evaluate(args, cfg: dict) -> None:
    """Evaluate the pipeline against COCO ground-truth annotations."""
    from torch.utils.data import DataLoader

    from data.data.dataset import VehiDEDataset, build_transforms
    from evaluate.evaluate import evaluate_pipeline

    eval_cfg = cfg.get("evaluation", {})
    split = args.split
    ann_file = "Test_annotations_coco.json" if split == "test" else "Train_annotations_coco.json"
    data_root = args.data_root or cfg.get("dataset", {}).get("root", "data/data")
    metric_iou_threshold = args.iou_threshold or eval_cfg.get("iou_threshold", 0.5)
    batch_size = args.batch_size or eval_cfg.get("batch_size", 1)
    num_workers = eval_cfg.get("num_workers", 2)
    output_path = args.output or Path(eval_cfg.get("output_dir", "results/evaluation")) / "metrics.json"

    logger.info("Loading dataset: %s / %s", data_root, split)
    dataset = VehiDEDataset(
        dataset_root=data_root,
        split=split,
        annotation_file=ann_file,
        transforms=build_transforms(train=False, normalize=False),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: tuple(zip(*batch)),
    )

    pipeline = _build_pipeline(args, cfg)
    logger.info("Running pipeline evaluation on %d samples...", len(dataset))
    metrics = evaluate_pipeline(pipeline, loader, iou_threshold=metric_iou_threshold)

    print(json.dumps(metrics, indent=2))
    logger.info("mAP@%.2f      : %.4f", metric_iou_threshold, metrics.get("mAP", 0))
    logger.info("mean mask IoU : %.4f", metrics.get("mean_mask_iou", 0))
    logger.info("det. accuracy : %.4f", metrics.get("detection_accuracy", 0))

    out = Path(str(output_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Metrics saved -> %s", out)


# =============================================================================
# Sub-command: app
# =============================================================================

def cmd_app(args, cfg: dict) -> None:
    """Launch the FastAPI backend (api.main:app) that the React frontend targets."""
    import os

    import uvicorn

    api_cfg = cfg.get("api", {})
    host = args.host or api_cfg.get("host", "0.0.0.0")
    port = args.port or api_cfg.get("port", 8000)

    # api.main reads CORS origins from the CORS_ORIGINS env var; seed it from config.
    cors_origins = api_cfg.get("cors_origins")
    if cors_origins:
        os.environ.setdefault("CORS_ORIGINS", ",".join(cors_origins))

    logger.info("Launching FastAPI backend on %s:%d...", host, port)
    uvicorn.run("api.main:app", host=host, port=port)


def cmd_gradio(args, cfg: dict) -> None:
    """Launch the legacy Gradio web UI."""
    import importlib.util

    port = args.port or 7860
    share = args.share

    spec = importlib.util.spec_from_file_location(
        "gradio_app",
        Path(__file__).resolve().parent / "app" / "gradio_app.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    demo = module.build_ui()
    logger.info("Launching Gradio UI on port %d (share=%s)...", port, share)
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=share,
        show_error=True,
    )


# =============================================================================
# Argument parser
# =============================================================================

def _add_detector_threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="YOLO confidence threshold (overrides config)",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=None,
        help="Backward-compatible alias for --conf-threshold",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="VANTAGE-X - YOLOv11-seg + Qwen2.5-VL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file (default: configs/config.yaml)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Analyse one or more images")
    p_run.add_argument(
        "--image",
        required=True,
        help="Image path, directory, or glob pattern (for example data/data/test/*.jpg)",
    )
    p_run.add_argument(
        "--output",
        default="results/",
        help="Directory to save annotated images and reports (default: results/)",
    )
    p_run.add_argument("--no-vlm", action="store_true", help="Skip Qwen2.5-VL for faster inference")
    _add_detector_threshold_args(p_run)

    p_batch = sub.add_parser("batch", help="Batch-process a folder of images")
    p_batch.add_argument("--folder", required=True, help="Folder containing vehicle images")
    p_batch.add_argument(
        "--output",
        default="results/batch/",
        help="Output directory (default: results/batch/)",
    )
    p_batch.add_argument("--no-vlm", action="store_true", help="Skip Qwen2.5-VL for faster inference")
    _add_detector_threshold_args(p_batch)

    p_eval = sub.add_parser("evaluate", help="Evaluate the pipeline on COCO ground-truth")
    p_eval.add_argument("--data-root", default=None, help="Dataset root directory")
    p_eval.add_argument("--split", default="test", choices=["train", "test"])
    p_eval.add_argument("--iou-threshold", type=float, default=None, help="Metric IoU threshold")
    p_eval.add_argument("--batch-size", type=int, default=None)
    p_eval.add_argument("--output", default=None, help="Save metrics JSON here")
    p_eval.add_argument("--no-vlm", action="store_true", help="Skip Qwen2.5-VL during evaluation")
    _add_detector_threshold_args(p_eval)

    p_app = sub.add_parser("app", help="Launch the FastAPI backend")
    p_app.add_argument("--host", default=None)
    p_app.add_argument("--port", type=int, default=None)

    p_gradio = sub.add_parser("gradio", help="Launch the legacy Gradio web UI")
    p_gradio.add_argument("--port", type=int, default=None)
    p_gradio.add_argument("--share", action="store_true", help="Create a public share link")

    return parser


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = _load_config(args.config)

    log_level = cfg.get("logging", {}).get("level", "INFO")
    logging.getLogger().setLevel(getattr(logging, log_level, logging.INFO))

    dispatch = {
        "run": cmd_run,
        "batch": cmd_batch,
        "evaluate": cmd_evaluate,
        "app": cmd_app,
        "gradio": cmd_gradio,
    }
    dispatch[args.command](args, cfg)


if __name__ == "__main__":
    main()
