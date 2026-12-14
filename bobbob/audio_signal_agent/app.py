"""
Flask Backend - Audio Signal Processing Assistant Agent
Provides REST API endpoints for the web UI.
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import os
import tempfile
import traceback

from utils.watsonx_client import ask_watsonx, analyze_audio_features, suggest_processing_pipeline, list_available_models
from utils.audio_processor import (
    load_audio,
    extract_features,
    generate_all_plots,
    save_temp_audio,
)

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "aiff", "aif", "m4a", "webm"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────
# HTML Routes
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main application page."""
    return render_template("index.html")


@app.route("/analyze")
def analyze_page():
    """Serve the audio analysis page."""
    return render_template("analyze.html")


@app.route("/chat")
def chat_page():
    """Serve the AI chat page."""
    return render_template("chat.html")


@app.route("/about")
def about_page():
    """Serve the about page."""
    return render_template("about.html")


# ─────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "service": "Audio Signal Processing Assistant Agent"})


@app.route("/api/models", methods=["GET"])
def get_models():
    """Return available WatsonX models."""
    return jsonify({"models": list_available_models()})


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Chat endpoint - sends user message to WatsonX and returns response.

    Request JSON:
        {
            "message": "...",
            "history": [["user", "..."], ["assistant", "..."]],
            "model_id": "ibm/granite-13b-chat-v2"
        }
    """
    data = request.get_json(force=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' in request body"}), 400

    user_message = data.get("message", "").strip()
    chat_history = data.get("history", [])
    model_id = data.get("model_id", "ibm/granite-13b-chat-v2")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    response = ask_watsonx(user_message, chat_history=chat_history, model_id=model_id)
    return jsonify({"response": response})


@app.route("/api/upload", methods=["POST"])
def upload_audio():
    """
    Upload an audio file and extract features + visualizations.

    Returns:
        JSON with features dict and base64-encoded plot images.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    try:
        # Save to temp file
        file_bytes = file.read()
        suffix = "." + file.filename.rsplit(".", 1)[1].lower()
        tmp_path = save_temp_audio(file_bytes, suffix=suffix)

        # Load & process
        y, sr = load_audio(tmp_path)
        features = extract_features(y, sr)
        plots = generate_all_plots(y, sr)

        # AI analysis of features
        ai_analysis = analyze_audio_features(features)

        # Cleanup
        os.unlink(tmp_path)

        return jsonify({
            "filename": file.filename,
            "features": features,
            "plots": plots,
            "ai_analysis": ai_analysis,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/pipeline", methods=["POST"])
def get_pipeline():
    """
    Request a WatsonX-suggested audio processing pipeline.

    Request JSON:
        {
            "task": "...",
            "audio_info": {...}
        }
    """
    data = request.get_json(force=True)
    task = data.get("task", "").strip()
    audio_info = data.get("audio_info", {})

    if not task:
        return jsonify({"error": "Missing 'task' in request body"}), 400

    suggestion = suggest_processing_pipeline(task, audio_info)
    return jsonify({"pipeline": suggestion})


@app.route("/api/analyze_text", methods=["POST"])
def analyze_text():
    """
    Ask a DSP/audio question without uploading a file.

    Request JSON:
        { "question": "...", "model_id": "..." }
    """
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    model_id = data.get("model_id", "ibm/granite-13b-chat-v2")

    if not question:
        return jsonify({"error": "Missing 'question'"}), 400

    response = ask_watsonx(question, model_id=model_id)
    return jsonify({"answer": response})


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"🎵 Audio Signal Processing Assistant Agent starting on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
