
"""
API route definitions for VANTAGE-X.

Endpoints
---------
POST /api/analyze          Upload an image and run the damage pipeline.
GET  /api/results/{id}     Retrieve cached analysis results.
GET  /api/report/{id}/pdf  Download a PDF report for a previous analysis.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# In-memory result cache:  image_id -> result dict
# ---------------------------------------------------------------------------
_results_cache: Dict[str, dict] = {}

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_UPLOADS_DIR = _STATIC_DIR / "uploads"
_RESULTS_DIR = _STATIC_DIR / "results"

# ---------------------------------------------------------------------------
# Lazy pipeline singleton
# ---------------------------------------------------------------------------
_pipeline = None


def _get_pipeline():
    """Instantiate the DamagePipeline once, using configs/config.yaml."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    import yaml

    from pipeline.damage_pipeline import DamagePipeline

    config_path = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    import os

    yolo_cfg = cfg.get("yolo", {})
    vlm_cfg = cfg.get("qwen_vlm", {})
    pipe_cfg = cfg.get("pipeline", {})

    weights = os.getenv("YOLO_WEIGHTS_PATH") or yolo_cfg.get("weights")

    _pipeline = DamagePipeline(
        yolo_weights=weights,
        conf_threshold=yolo_cfg.get("conf_threshold", 0.25),
        yolo_iou_threshold=yolo_cfg.get("iou_threshold", 0.45),
        yolo_imgsz=yolo_cfg.get("imgsz", 640),
        run_vlm=vlm_cfg.get("run_vlm", True),
        min_mask_fraction=pipe_cfg.get("min_mask_fraction", 1e-5),
        vlm_model_id=vlm_cfg.get("model_id"),
        vlm_dtype=vlm_cfg.get("dtype"),
        vlm_max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
    )
    logger.info("DamagePipeline initialised.")
    return _pipeline


# ============================================================================
# POST /api/analyze
# ============================================================================

@router.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    run_vlm: bool = Form(True),
):
    """Accept a multipart image upload, run the pipeline, return results."""
    from utils.report import generate_report
    from utils.visualization import draw_results

    image_id = str(uuid.uuid4())

    # --- Save uploaded image ---
    upload_path = _UPLOADS_DIR / f"{image_id}.jpg"
    contents = await file.read()
    upload_path.write_bytes(contents)
    logger.info("Saved upload: %s (%d bytes)", upload_path.name, len(contents))

    # --- Run pipeline ---
    pipeline = _get_pipeline()
    pipeline.detector.conf_threshold = conf_threshold
    # Honour the per-request toggle, but never turn the VLM back on once the
    # pipeline has found it unavailable (it drops the analyser on failure).
    pipeline.run_vlm = bool(run_vlm) and pipeline.analyser is not None
    result = pipeline.run(str(upload_path))
    pipeline.run_vlm = pipeline.analyser is not None

    # --- Save annotated image ---
    annotated_path = _RESULTS_DIR / f"{image_id}_annotated.jpg"
    vis = draw_results(image_path=str(upload_path), pipeline_result=result)
    vis.save(str(annotated_path))
    logger.info("Saved annotated image: %s", annotated_path.name)

    # --- Build response ---
    report_dict = generate_report(result)
    text_report = result.to_report()

    response = {
        "image_id": image_id,
        "original_image_url": f"/api/static/uploads/{image_id}.jpg",
        "annotated_image_url": f"/api/static/results/{image_id}_annotated.jpg",
        "report": report_dict,
        "text_report": text_report,
        "processing_times": report_dict["processing_times"],
    }

    # Cache for later retrieval / PDF generation
    _results_cache[image_id] = {
        **response,
        "_annotated_path": str(annotated_path),
    }

    return response


# ============================================================================
# GET /api/results/{image_id}
# ============================================================================

@router.get("/api/results/{image_id}")
async def get_results(image_id: str):
    """Return previously cached analysis results."""
    if image_id not in _results_cache:
        raise HTTPException(status_code=404, detail="Result not found. Run /api/analyze first.")

    cached = {k: v for k, v in _results_cache[image_id].items() if not k.startswith("_")}
    return cached


# ============================================================================
# GET /api/report/{image_id}/pdf
# ============================================================================

@router.get("/api/report/{image_id}/pdf")
async def download_pdf_report(image_id: str):
    """Generate and return a PDF report for a previous analysis."""
    from api.pdf_report import generate_pdf

    if image_id not in _results_cache:
        raise HTTPException(status_code=404, detail="Result not found. Run /api/analyze first.")

    cached = _results_cache[image_id]
    report_dict = cached["report"]
    annotated_path = cached["_annotated_path"]

    pdf_path = str(_RESULTS_DIR / f"{image_id}_report.pdf")
    generate_pdf(
        report_dict=report_dict,
        annotated_image_path=annotated_path,
        output_path=pdf_path,
    )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"VANTAGE-X_Report_{image_id}.pdf",
    )