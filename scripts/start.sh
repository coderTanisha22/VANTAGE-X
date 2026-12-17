

#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "  VANTAGE-X - Vehicle Damage Intelligence"
echo "=========================================="

# Check for weights
WEIGHTS_PATH="${YOLO_WEIGHTS_PATH:-weights/best.pt}"
if [ ! -f "$WEIGHTS_PATH" ]; then
    echo ""
    echo "WARNING: YOLO weights not found at: $WEIGHTS_PATH"
    echo "Place your fine-tuned best.pt in the weights/ directory"
    echo "Or set YOLO_WEIGHTS_PATH environment variable"
    echo ""
fi

# Create required directories
mkdir -p api/static/uploads api/static/results

# Start the server
echo "Starting VANTAGE-X on port ${PORT:-8000}..."
exec uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}" \
    --workers "${WORKERS:-1}" \
    --log-level info