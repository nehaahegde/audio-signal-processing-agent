#!/bin/bash
# start.sh — Linux/macOS startup script for Audio Signal Processing Agent

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "============================================================"
echo "  Audio Signal Processing Assistant Agent"
echo "  Powered by IBM WatsonX AI"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3.9+."
    exit 1
fi

# Install dependencies
echo "[1/3] Installing dependencies..."
pip install -r requirements.txt --quiet
echo "      Done."

echo ""
echo "[2/3] Starting Flask API on http://localhost:5000 (background)"
python3 app.py &
FLASK_PID=$!
echo "      Flask PID: $FLASK_PID"
sleep 2

echo ""
echo "[3/3] Launching Streamlit UI on http://localhost:8501"
echo "      (Press Ctrl+C to stop)"
echo ""

python3 -m streamlit run streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --theme.base dark \
    --theme.primaryColor "#00d4ff" \
    --theme.backgroundColor "#0d0d1a" \
    --theme.secondaryBackgroundColor "#1a1a2e" \
    --theme.textColor "#e0e0f0"

# Cleanup Flask on exit
kill $FLASK_PID 2>/dev/null || true
