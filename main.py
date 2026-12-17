"""
Command line for VANTAGE-X.

  python main.py run --image car.jpg
  python main.py batch --folder photos/
  python main.py evaluate --split test
  python main.py app
  python main.py gradio
"""

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

from pipeline.damage_pipeline import build_pipeline, load_config
from utils.report import generate_report, save_report, text_report
from utils.visualization import draw_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(path):
    """Accept a file, a folder or a pattern like photos/*.jpg."""
    if Path(path).is_dir():
        images = [p for p in sorted(Path(path).iterdir()) if p.suffix.lower() in IMAGE_TYPES]
    else:
        images = [Path(p) for p in sorted(glob.glob(path))] or [Path(path)]
    if not images or not images[0].exists():
        sys.exit(f"No images found: {path}")
    return images


def cmd_run(args, cfg):
    images = find_images(args.image)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(cfg, run_vlm=not args.no_vlm)

    for path in images:
        result = pipeline.run(path, conf=args.conf_threshold)
        draw_results(path, result).save(output / f"{path.stem}_annotated.jpg")
        save_report(result, output / f"{path.stem}_report.txt", "txt")
        save_report(result, output / f"{path.stem}_report.json", "json")
        save_report(result, output / f"{path.stem}_report.md", "markdown")
        print(text_report(result))
    logger.info("Saved to %s", output)


def cmd_batch(args, cfg):
    images = find_images(args.folder)
    output = Path(args.output)
    (output / "annotated").mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(cfg, run_vlm=not args.no_vlm)

    summary = []
    for i, path in enumerate(images, start=1):
        logger.info("[%d/%d] %s", i, len(images), path.name)
        try:
            result = pipeline.run(path, conf=args.conf_threshold)
            draw_results(path, result).save(output / "annotated" / f"{path.stem}_annotated.jpg")
            save_report(result, output / "reports" / f"{path.stem}_report.md")
            summary.append({"file": path.name, **generate_report(result)})
        except Exception as e:
            # One bad image shouldn't stop the whole batch.
            logger.warning("Skipping %s: %s", path.name, e)
            summary.append({"file": path.name, "error": str(e)})

    (output / "batch_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Saved to %s", output)


def cmd_evaluate(args, cfg):
    from evaluate.evaluate import evaluate, false_positive_rate

    if args.weights:
        cfg["yolo"]["weights"] = args.weights
    if args.conf_threshold is not None:
        cfg["yolo"]["conf_threshold"] = args.conf_threshold
    pipeline = build_pipeline(cfg, run_vlm=False)
    logging.getLogger("pipeline").setLevel(logging.WARNING)  # keep the progress bar readable

    metrics = evaluate(pipeline, args.data_root, args.split, args.iou_threshold, args.damaged_only, args.max_images)
    if args.clean_images:
        metrics.update(false_positive_rate(pipeline, args.data_root, args.split, args.max_images))

    text = json.dumps(metrics, indent=2)
    print(text)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)


def cmd_app(args, cfg):
    import uvicorn

    uvicorn.run("api.main:app", host=args.host or cfg["api"]["host"], port=args.port or cfg["api"]["port"])


def cmd_gradio(args, cfg):
    from app.gradio_app import build_ui

    build_ui(cfg).launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True)


def main():
    parser = argparse.ArgumentParser(description="VANTAGE-X vehicle damage detection")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="analyse one image, a folder or a pattern")
    p.add_argument("--image", required=True)
    p.add_argument("--output", default="results/")
    p.add_argument("--no-vlm", action="store_true", help="skip Qwen")
    p.add_argument("--conf-threshold", type=float)
    p.set_defaults(func=cmd_run)

    p = commands.add_parser("batch", help="analyse a folder and write a summary")
    p.add_argument("--folder", required=True)
    p.add_argument("--output", default="results/batch/")
    p.add_argument("--no-vlm", action="store_true", help="skip Qwen")
    p.add_argument("--conf-threshold", type=float)
    p.set_defaults(func=cmd_batch)

    p = commands.add_parser("evaluate", help="measure accuracy on the dataset")
    p.add_argument("--data-root", default="data/data")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--weights", help="use other YOLO weights")
    p.add_argument("--conf-threshold", type=float)
    p.add_argument("--iou-threshold", type=float, default=0.5)
    p.add_argument("--max-images", type=int)
    p.add_argument("--damaged-only", action="store_true", help="only images that have annotations")
    p.add_argument("--clean-images", action="store_true", help="also test on undamaged cars")
    p.add_argument("--output", default="results/evaluation/metrics.json")
    p.set_defaults(func=cmd_evaluate)

    p = commands.add_parser("app", help="start the web app")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_app)

    p = commands.add_parser("gradio", help="start the Gradio demo")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public link")
    p.set_defaults(func=cmd_gradio)

    args = parser.parse_args()
    args.func(args, load_config())


if __name__ == "__main__":
    main()
