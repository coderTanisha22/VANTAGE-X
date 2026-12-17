

"""
FastAPI application for VANTAGE-X vehicle damage analysis.

Wraps the existing DamagePipeline behind a REST API with endpoints
for image upload/analysis, result retrieval, and PDF report download.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so pipeline/utils imports work.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routers import router

logger = logging.getLogger(__name__)

ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

app = FastAPI(
    title="VANTAGE-X API",
    description="Vehicle damage detection, segmentation, and analysis API",
    version="1.0.0",
)

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Static file mounts ---
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
(STATIC_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(STATIC_DIR / "results").mkdir(parents=True, exist_ok=True)

app.mount("/api/static/uploads", StaticFiles(directory=str(STATIC_DIR / "uploads")), name="uploads")
app.mount("/api/static/results", StaticFiles(directory=str(STATIC_DIR / "results")), name="results")

# --- Routes ---
app.include_router(router)


# --- Health check ---
@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "VANTAGE-X API"}


# --- Startup event ---
# --- Serve React frontend in production ---
FRONTEND_DIR = (Path(__file__).resolve().parents[1] / "frontend" / "dist").resolve()
if FRONTEND_DIR.exists():
    from fastapi.responses import FileResponse as _FR

    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="frontend-assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        # full_path is client-controlled: "..%2f" or a leading "/" would otherwise
        # escape the build directory and expose arbitrary files.
        file_path = (FRONTEND_DIR / full_path).resolve()
        if file_path.is_relative_to(FRONTEND_DIR) and file_path.is_file():
            return _FR(str(file_path))
        return _FR(str(FRONTEND_DIR / "index.html"))


@app.on_event("startup")
async def on_startup():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.info("VANTAGE-X API is ready.")