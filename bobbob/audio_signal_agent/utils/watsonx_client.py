"""
WatsonX AI Client for Audio Signal Processing Assistant Agent
Handles all IBM WatsonX API interactions.
Compatible with ibm-watsonx-ai >= 1.9.0
"""

from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# DecodingMethods moved in newer SDK versions — fall back to string literals
try:
    from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
    _GREEDY = DecodingMethods.GREEDY
except ImportError:
    _GREEDY = "greedy"

import os


# Load from config.env if present
from dotenv import load_dotenv as _load_dotenv
import pathlib as _pathlib
_env_path = _pathlib.Path(__file__).parent.parent / "config.env"
if _env_path.exists():
    _load_dotenv(_env_path)

WATSONX_API_KEY = os.environ.get("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID", "")
WATSONX_URL = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

_CREDS_MISSING_MSG = (
    "⚠️ WatsonX credentials not configured.\n\n"
    "Steps to fix:\n"
    "  1. Copy config.env.example → config.env\n"
    "  2. Set WATSONX_API_KEY and WATSONX_PROJECT_ID\n"
    "  3. Get credentials at: https://cloud.ibm.com/resources"
)


def _creds_ok() -> bool:
    placeholders = {"", "your_watsonx_api_key_here", "your_watsonx_project_id_here"}
    return WATSONX_API_KEY not in placeholders and WATSONX_PROJECT_ID not in placeholders


def get_watsonx_client():
    """Initialize and return an IBM WatsonX API client."""
    credentials = Credentials(
        url=WATSONX_URL,
        api_key=WATSONX_API_KEY,
    )
    client = APIClient(credentials)
    client.set.default_project(WATSONX_PROJECT_ID)
    return client


def get_model(model_id: str = "ibm/granite-13b-chat-v2") -> ModelInference:
    """Return a WatsonX ModelInference instance."""
    credentials = Credentials(
        url=WATSONX_URL,
        api_key=WATSONX_API_KEY,
    )
    params = {
        GenParams.DECODING_METHOD: _GREEDY,
        GenParams.MAX_NEW_TOKENS: 1024,
        GenParams.MIN_NEW_TOKENS: 10,
        GenParams.TEMPERATURE: 0.7,
        GenParams.TOP_K: 50,
        GenParams.TOP_P: 1,
        GenParams.REPETITION_PENALTY: 1.1,
    }
    model = ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=WATSONX_PROJECT_ID,
        params=params,
    )
    return model


AUDIO_SYSTEM_PROMPT = """You are an expert Audio Signal Processing Assistant powered by IBM WatsonX AI.
You specialize in:
- Digital Signal Processing (DSP) theory and practice
- Audio feature extraction (MFCCs, spectrograms, chroma features, etc.)
- Noise reduction and audio enhancement techniques
- Audio classification, segmentation, and analysis
- Fourier transforms, wavelets, and spectral analysis
- Speech processing, music analysis, and sound engineering
- Python audio libraries: librosa, scipy, soundfile, pydub
- Real-time audio processing pipelines
- Audio codec formats and compression
- Psychoacoustics and perceptual audio coding

Always provide:
1. Clear technical explanations with formulas when relevant
2. Python code examples using librosa, scipy, numpy
3. Practical recommendations for real-world applications
4. Comparison of different approaches when applicable

Be concise, accurate, and helpful. Format code with proper syntax highlighting markers.
"""


def ask_watsonx(user_message: str, chat_history: list = None, model_id: str = "ibm/granite-13b-chat-v2") -> str:
    """
    Send a message to WatsonX and get a response.

    Args:
        user_message: The user's question or request.
        chat_history: Optional list of previous (role, content) tuples.
        model_id: The WatsonX model to use.

    Returns:
        The AI response as a string.
    """
    if not _creds_ok():
        return _CREDS_MISSING_MSG
    try:
        model = get_model(model_id)

        # Build conversation context
        history_text = ""
        if chat_history:
            for role, content in chat_history[-6:]:  # last 6 turns
                label = "User" if role == "user" else "Assistant"
                history_text += f"{label}: {content}\n"

        full_prompt = f"""{AUDIO_SYSTEM_PROMPT}

Conversation History:
{history_text}
User: {user_message}
Assistant:"""

        response = model.generate_text(prompt=full_prompt)
        return response.strip() if response else "I'm sorry, I could not generate a response. Please try again."

    except Exception as e:
        return f"⚠️ WatsonX API Error: {str(e)}\n\nPlease verify your API key, project ID, and model availability."


def analyze_audio_features(features: dict) -> str:
    """
    Ask WatsonX to analyze extracted audio features.

    Args:
        features: Dictionary of audio features extracted by librosa.

    Returns:
        AI analysis as a string.
    """
    feature_summary = []
    for key, value in features.items():
        if isinstance(value, (int, float)):
            feature_summary.append(f"- {key}: {value:.4f}")
        elif isinstance(value, str):
            feature_summary.append(f"- {key}: {value}")

    feature_text = "\n".join(feature_summary)

    prompt = f"""You are an expert audio analyst. Analyze the following extracted audio features and provide:
1. A summary of the audio characteristics
2. Likely audio type/genre/content
3. Quality assessment
4. Recommendations for processing or enhancement

Extracted Audio Features:
{feature_text}

Provide a detailed, structured analysis:"""

    if not _creds_ok():
        return _CREDS_MISSING_MSG
    try:
        model = get_model()
        response = model.generate_text(prompt=prompt)
        return response.strip() if response else "Analysis unavailable."
    except Exception as e:
        return f"⚠️ Analysis error: {str(e)}"


def suggest_processing_pipeline(task: str, audio_info: dict = None) -> str:
    """
    Ask WatsonX to suggest an audio processing pipeline.

    Args:
        task: Description of the audio processing task.
        audio_info: Optional dict with audio metadata (sample_rate, duration, channels).

    Returns:
        Suggested pipeline as a string.
    """
    info_text = ""
    if audio_info:
        info_text = f"\nAudio File Info:\n"
        for k, v in audio_info.items():
            info_text += f"  - {k}: {v}\n"

    prompt = f"""{AUDIO_SYSTEM_PROMPT}

Task: {task}
{info_text}

Please provide a complete Python code pipeline with step-by-step explanation using librosa and scipy:"""

    if not _creds_ok():
        return _CREDS_MISSING_MSG
    try:
        model = get_model()
        response = model.generate_text(prompt=prompt)
        return response.strip() if response else "Pipeline suggestion unavailable."
    except Exception as e:
        return f"⚠️ Pipeline suggestion error: {str(e)}"


def list_available_models() -> list:
    """Return a list of available WatsonX foundation models suitable for this app."""
    return [
        {"id": "ibm/granite-13b-chat-v2", "name": "IBM Granite 13B Chat v2 (Recommended)"},
        {"id": "ibm/granite-3-8b-instruct", "name": "IBM Granite 3 8B Instruct"},
        {"id": "meta-llama/llama-3-70b-instruct", "name": "Meta LLaMA 3 70B Instruct"},
        {"id": "meta-llama/llama-3-8b-instruct", "name": "Meta LLaMA 3 8B Instruct"},
        {"id": "mistralai/mixtral-8x7b-instruct-v01", "name": "Mistral Mixtral 8x7B Instruct"},
    ]
