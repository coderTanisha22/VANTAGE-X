# VANTAGE-X

**Visual Analytics and Transformers for Autonomous Generalized Evaluation**

Finds vehicle damage with YOLOv11-seg and can use Qwen2.5-VL to describe the severity and location of each damage.

## Project Layout

```text
main.py                          command line entry point
pipeline/damage_pipeline.py      runs YOLO, then Qwen (start reading here)
models/yolo_detector.py          YOLO wrapper
models/qwen_vlm.py               Qwen wrapper (local or remote API)
models/damage.py                 the Damage class and the list of damage types
utils/                           drawing and text/JSON/Markdown reports
api/                             FastAPI backend and PDF report
frontend/                        React app
app/                             Gradio demo
evaluate/                        metrics
train/                           training and YOLO label conversion
data/data/convert_via_to_coco.py original VehiDE annotations -> COCO
configs/config.yaml              settings
```

## Backend Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py app --port 8000
```

Useful backend routes:

- `GET /api/health`
- `POST /api/analyze`
- `GET /docs`

`POST /api/analyze` expects multipart form data:

- `file`: image upload
- `conf_threshold`: float
- `run_vlm`: `true` or `false`

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs on `http://localhost:5173` and proxies `/api` calls to `http://127.0.0.1:8000`.

To build the frontend for production:

```bash
cd frontend
npm run build
```

After that, the FastAPI backend can serve the built React app from `frontend/dist`.

## CLI Commands

### Analyse one image

```bash
python main.py run --image path/to/car.jpg --output results/
```

### Analyse a folder

```bash
python main.py batch --folder path/to/images --output results/batch/
```

### Evaluate on COCO annotations

```bash
python main.py evaluate --data-root data/data --split test
```

Add `--max-images 50` for a quick check or `--clean-images` to measure false positives on undamaged cars.

### Launch the backend

```bash
python main.py app --host 0.0.0.0 --port 8000
```

### Launch the legacy Gradio UI

```bash
python main.py gradio --port 7860
```

## Configuration

All settings are in `configs/config.yaml`. To use a hosted Qwen model instead of loading it locally, see `.env.example`.

## Prediction Results

Example prediction output (YOLOv11-seg):

![Prediction example](runs/segment/results/training/yolo11seg_damage/val_batch2_pred.jpg)


## Notes

- Model weights are not committed. Put the trained checkpoint at `weights/best.pt`.
- The API loads the models on the first request, so that one is slow.
- If Qwen is off or fails, severity is reported as "unknown".
