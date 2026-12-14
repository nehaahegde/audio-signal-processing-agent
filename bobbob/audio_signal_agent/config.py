"""
config.py — Application Configuration
Loads credentials from config.env or environment variables.

Setup:
    1. Copy config.env.example to config.env
    2. Fill in your WATSONX_API_KEY and WATSONX_PROJECT_ID
"""
import os
import sys
from dotenv import load_dotenv

# Load from config.env if present (takes precedence over system env)
_env_path = os.path.join(os.path.dirname(__file__), "config.env")
if os.path.exists(_env_path):
    load_dotenv(_env_path)

# ── WatsonX ──
WATSONX_API_KEY: str = os.environ.get("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID: str = os.environ.get("WATSONX_PROJECT_ID", "")
WATSONX_URL: str = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# ── Flask ──
FLASK_PORT: int = int(os.environ.get("FLASK_PORT", 5000))
FLASK_DEBUG: bool = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

# ── Streamlit ──
STREAMLIT_PORT: int = int(os.environ.get("STREAMLIT_PORT", 8501))

# ── Upload ──
MAX_UPLOAD_MB: int = 50
ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "aiff", "aif", "m4a", "webm"}


def check_credentials() -> tuple[bool, str]:
    """
    Verify that WatsonX credentials are set.

    Returns:
        (ok: bool, message: str)
    """
    missing = []
    if not WATSONX_API_KEY or WATSONX_API_KEY == "your_watsonx_api_key_here":
        missing.append("WATSONX_API_KEY")
    if not WATSONX_PROJECT_ID or WATSONX_PROJECT_ID == "your_watsonx_project_id_here":
        missing.append("WATSONX_PROJECT_ID")

    if missing:
        guide = (
            f"⚠️  Missing WatsonX credentials: {', '.join(missing)}\n\n"
            "To fix:\n"
            "  1. Copy config.env.example → config.env\n"
            "  2. Set WATSONX_API_KEY and WATSONX_PROJECT_ID in config.env\n"
            "  3. Get credentials at: https://cloud.ibm.com/resources\n"
        )
        return False, guide

    return True, "Credentials OK"
