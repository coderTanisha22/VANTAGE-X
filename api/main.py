import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.pdf_report import generate_pdf
from pipeline.damage_pipeline import build_pipeline, load_config
from utils.report import generate_report, text_report
from utils.visualization import draw_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")

ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = ROOT / "api" / "static" / "uploads"
RESULTS_DIR = ROOT / "api" / "static" / "results"
FRONTEND_DIR = ROOT / "frontend" / "dist"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

cfg = load_config()
pipeline = None  # loaded on the first request
results = {}  # image_id -> response, lost when the server restarts

app = FastAPI(title="VANTAGE-X API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["api"]["cors_origins"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/api/static/uploads", StaticFiles(directory=UPLOADS_DIR))
app.mount("/api/static/results", StaticFiles(directory=RESULTS_DIR))


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "VANTAGE-X API"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), conf_threshold: float = Form(0.25), run_vlm: bool = Form(True)):
    global pipeline
    if pipeline is None:
        pipeline = build_pipeline(cfg)

    image_id = str(uuid.uuid4())
    upload_path = UPLOADS_DIR / f"{image_id}.jpg"
    upload_path.write_bytes(await file.read())

    result = pipeline.run(upload_path, conf=conf_threshold, use_vlm=run_vlm)
    draw_results(upload_path, result).save(RESULTS_DIR / f"{image_id}_annotated.jpg")

    report = generate_report(result)
    results[image_id] = {
        "image_id": image_id,
        "original_image_url": f"/api/static/uploads/{image_id}.jpg",
        "annotated_image_url": f"/api/static/results/{image_id}_annotated.jpg",
        "report": report,
        "text_report": text_report(result),
        "processing_times": report["processing_times"],
    }
    return results[image_id]


@app.get("/api/results/{image_id}")
async def get_results(image_id: str):
    if image_id not in results:
        raise HTTPException(404, "Result not found. Run /api/analyze first.")
    return results[image_id]


@app.get("/api/report/{image_id}/pdf")
async def download_pdf(image_id: str):
    if image_id not in results:
        raise HTTPException(404, "Result not found. Run /api/analyze first.")

    pdf_path = RESULTS_DIR / f"{image_id}_report.pdf"
    generate_pdf(results[image_id]["report"], RESULTS_DIR / f"{image_id}_annotated.jpg", pdf_path)
    return FileResponse(pdf_path, media_type="application/pdf", filename=f"VANTAGE-X_Report_{image_id}.pdf")


# Serve the built React app. This must stay last because it matches every URL.
if FRONTEND_DIR.exists():

    @app.get("/{path:path}")
    async def frontend(path: str):
        file = (FRONTEND_DIR / path).resolve()
        # Without this check, a path like ../../.env could read any file on the machine.
        if file.is_relative_to(FRONTEND_DIR) and file.is_file():
            return FileResponse(file)
        return FileResponse(FRONTEND_DIR / "index.html")
