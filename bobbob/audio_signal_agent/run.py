#!/usr/bin/env python3
"""
run.py — Unified launcher for Audio Signal Processing Assistant Agent.

Usage:
    python run.py              → Launch Streamlit (default)
    python run.py --flask      → Launch Flask web server
    python run.py --both       → Launch both Flask + Streamlit concurrently
    python run.py --streamlit  → Launch Streamlit UI
"""
import sys
import os
import subprocess
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_flask():
    print("\n🌐 Starting Flask server on http://0.0.0.0:5000 ...")
    os.chdir(BASE_DIR)
    subprocess.run(
        [sys.executable, "app.py"],
        env={**os.environ, "FLASK_PORT": "5000", "FLASK_DEBUG": "false"},
        cwd=BASE_DIR,
    )


def run_streamlit():
    print("\n🎛  Starting Streamlit app on http://localhost:8501 ...")
    os.chdir(BASE_DIR)
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "true",
            "--theme.base", "dark",
            "--theme.primaryColor", "#00d4ff",
            "--theme.backgroundColor", "#0d0d1a",
            "--theme.secondaryBackgroundColor", "#1a1a2e",
            "--theme.textColor", "#e0e0f0",
        ],
        cwd=BASE_DIR,
    )


def run_both():
    print("\n🚀 Starting both Flask (port 5000) and Streamlit (port 8501)...")
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    time.sleep(2)
    run_streamlit()


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--flask" in args:
        run_flask()
    elif "--streamlit" in args:
        run_streamlit()
    elif "--both" in args:
        run_both()
    else:
        # Default: Streamlit
        run_streamlit()
