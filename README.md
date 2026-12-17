# VANTAGE-X

**Visual Analytics and Transformers for Autonomous Generalized Evaluation**

VANTAGE-X detects vehicle damage with YOLOv11-seg and can optionally run Qwen2.5-VL on each damaged region for severity and location reasoning. The repo now includes:

- a FastAPI backend for model inference
- a React frontend for image upload and report review
- the existing training, evaluation, and CLI pipeline code
- the legacy Gradio UI for quick demos

## Project Layout

```text
.
├── backend/                 # FastAPI backend
├── frontend/                # React + Vite frontend
├── app/                     # Legacy Gradio UI
├── configs/                 # Runtime configuration
├── data/                    # Dataset utilities and templates
├── evaluate/                # Evaluation scripts
├── models/                  # YOLO and Qwen wrappers
├── pipeline/                # Core damage pipeline
├── train/                   # Training and conversion scripts
├── utils/                   # Reports and visualization helpers
└── main.py                  # CLI entry point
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

### Launch the backend

```bash
python main.py app --host 0.0.0.0 --port 8000
```

### Launch the legacy Gradio UI

```bash
python main.py gradio --port 7860
```

## Configuration

Main settings live in `configs/config.yaml`.

Important values:

- `yolo.weights`: path to YOLO checkpoint
- `yolo.conf_threshold`: default detector confidence
- `yolo.iou_threshold`: detector IoU threshold
- `qwen_vlm.run_vlm`: enable region reasoning
- `api.port`: FastAPI port
- `api.cors_origins`: allowed frontend origins


## Prediction Results

Example prediction output (YOLOv11-seg):

![Prediction example](runs/segment/results/training/yolo11seg_damage/val_batch2_pred.jpg)


## Notes

- Model weights are not committed, so inference needs local checkpoints.
- The backend lazily loads the models on first use.
- The frontend is a thin client; the existing `DamagePipeline` still drives all inference logic.


