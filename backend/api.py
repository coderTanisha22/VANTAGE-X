"""FastAPI application for VANTAGE-X inference."""

from __future__ import annotations

import base64
import io
import logging
import threading
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from pipeline.damage_pipeline import DamagePipeline
from utils.report import generate_report
from utils.visualization import draw_results

logger = logging.getLogger(__name__)


def _load_config(config_path: str) -> dict:
    """Load YAML config from absolute path or project-relative path."""
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = Path(__file__).resolve().parents[1] / cfg_path

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning("Could not load config %s: %s", cfg_path, exc)
        return {}


def _build_pipeline(cfg: dict, conf_threshold: Optional[float], run_vlm: Optional[bool]) -> DamagePipeline:
    """Create a pipeline instance using config defaults and request overrides."""
    yolo_cfg = cfg.get("yolo", {})
    vlm_cfg = cfg.get("qwen_vlm", {})
    pipe_cfg = cfg.get("pipeline", {})

    resolved_conf = conf_threshold
    if resolved_conf is None:
        resolved_conf = yolo_cfg.get("conf_threshold", 0.25)

    resolved_run_vlm = run_vlm
    if resolved_run_vlm is None:
        resolved_run_vlm = bool(vlm_cfg.get("run_vlm", True))

    return DamagePipeline(
        yolo_weights=yolo_cfg.get("weights"),
        conf_threshold=float(resolved_conf),
        yolo_iou_threshold=yolo_cfg.get("iou_threshold", 0.45),
        yolo_imgsz=yolo_cfg.get("imgsz", 640),
        run_vlm=bool(resolved_run_vlm),
        min_mask_fraction=pipe_cfg.get("min_mask_fraction", 1e-5),
        vlm_model_id=vlm_cfg.get("model_id"),
        vlm_dtype=vlm_cfg.get("dtype"),
        vlm_max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
    )


def _encode_image_base64(image: Image.Image) -> str:
    """Encode PIL image to base64 JPEG for JSON transport."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(config_path: str = "configs/config.yaml") -> FastAPI:
    """Application factory used by CLI and ASGI servers."""
    cfg = _load_config(config_path)
    app = FastAPI(title="VANTAGE-X API", version="1.0.0")

    api_cfg = cfg.get("api", {})
    cors_origins = api_cfg.get("cors_origins") or ["*"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config = cfg
    app.state.pipeline = None
    app.state.pipeline_lock = threading.Lock()

    def _get_pipeline(conf_threshold: Optional[float], run_vlm: Optional[bool]) -> DamagePipeline:
        """Lazily initialize and update the shared inference pipeline."""
        with app.state.pipeline_lock:
            if app.state.pipeline is None:
                app.state.pipeline = _build_pipeline(app.state.config, conf_threshold, run_vlm)
                return app.state.pipeline

            pipeline: DamagePipeline = app.state.pipeline

            if conf_threshold is not None:
                pipeline.detector.conf_threshold = float(conf_threshold)

            if run_vlm is not None:
                if run_vlm and pipeline.analyser is None:
                    from models.qwen_vlm import QwenVLMAnalyzer

                    vlm_cfg = app.state.config.get("qwen_vlm", {})
                    pipeline.analyser = QwenVLMAnalyzer(
                        model_id=vlm_cfg.get("model_id", QwenVLMAnalyzer.DEFAULT_MODEL_ID),
                        dtype=vlm_cfg.get("dtype"),
                        max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
                    )
                pipeline.run_vlm = bool(run_vlm and pipeline.analyser is not None)

            return pipeline

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "pipeline_loaded": app.state.pipeline is not None,
        }

    @app.post("/api/analyze")
    async def analyze(
        file: UploadFile = File(...),
        conf_threshold: Optional[float] = Form(default=None),
        run_vlm: Optional[bool] = Form(default=None),
        include_annotated: bool = Form(default=True),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing uploaded file name")

        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except UnidentifiedImageError as exc:
            raise HTTPException(status_code=400, detail="Unsupported or invalid image") from exc

        try:
            pipeline = _get_pipeline(conf_threshold=conf_threshold, run_vlm=run_vlm)
            result = pipeline.run(image)
            report = generate_report(result)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Pipeline inference failed: %s", exc)
            raise HTTPException(status_code=500, detail="Pipeline inference failed") from exc

        payload = {
            "filename": file.filename,
            "report": report,
        }

        if include_annotated:
            annotated = draw_results(image, result)
            payload["annotated_image_base64"] = _encode_image_base64(annotated)
            payload["annotated_image_mime"] = "image/jpeg"

        return JSONResponse(payload)

    frontend_dist = (Path(__file__).resolve().parents[1] / "frontend" / "dist").resolve()
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(frontend_dist / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            # full_path is client-controlled; never serve files outside the build.
            candidate = (frontend_dist / full_path).resolve()
            if candidate.is_relative_to(frontend_dist) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(frontend_dist / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def root() -> dict:
            return {
                "message": "VANTAGE-X backend is running",
                "docs": "/docs",
                "health": "/api/health",
            }

    return app
