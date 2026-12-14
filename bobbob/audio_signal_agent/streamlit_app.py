"""
Streamlit Frontend — Audio Signal Processing Assistant Agent
Provides a rich interactive UI powered by IBM WatsonX AI.
"""

import streamlit as st
import numpy as np
import os
import sys
import tempfile
import base64
from io import BytesIO

# ── Add parent directory to path so utils can be imported ──
sys.path.insert(0, os.path.dirname(__file__))

from utils.watsonx_client import (
    ask_watsonx,
    analyze_audio_features,
    suggest_processing_pipeline,
    list_available_models,
)
from utils.audio_processor import (
    load_audio,
    extract_features,
    generate_all_plots,
    save_temp_audio,
)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Audio Signal Processing Assistant",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS Theme (Dark Blue / Neon)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0d0d1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e0e0e0;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d1a 0%, #1a1a2e 100%);
        border-right: 1px solid #333366;
    }
    /* Headers */
    h1, h2, h3 { color: #00d4ff !important; }
    h4, h5, h6 { color: #c0c0ff !important; }
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0066cc, #0044aa);
        color: white;
        border: 1px solid #00d4ff;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #0088ff, #0066cc);
        box-shadow: 0 0 12px rgba(0, 212, 255, 0.5);
    }
    /* File uploader */
    [data-testid="stFileUploader"] {
        border: 2px dashed #333366;
        border-radius: 12px;
        padding: 1rem;
        background: rgba(0, 0, 0, 0.3);
    }
    /* Chat messages */
    .chat-message-user {
        background: rgba(0, 68, 170, 0.3);
        border: 1px solid #0066cc;
        border-radius: 12px 12px 4px 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        color: #e0f0ff;
    }
    .chat-message-ai {
        background: rgba(0, 20, 50, 0.6);
        border: 1px solid #333366;
        border-radius: 12px 12px 12px 4px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        color: #e0e0e0;
    }
    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(0, 0, 0, 0.4);
        border: 1px solid #333366;
        border-radius: 10px;
        padding: 0.8rem;
    }
    [data-testid="stMetricValue"] { color: #00d4ff !important; }
    [data-testid="stMetricLabel"] { color: #9090cc !important; }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(0,0,0,0.3);
        border-radius: 8px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #9090cc;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #00d4ff !important;
        background: rgba(0, 68, 170, 0.3) !important;
        border-bottom: 2px solid #00d4ff;
    }
    /* Info boxes */
    .stInfo { background: rgba(0, 68, 170, 0.2); border-color: #0066cc; }
    .stSuccess { background: rgba(0, 100, 50, 0.2); border-color: #00aa66; }
    /* Code blocks */
    .stCodeBlock { background: rgba(0,0,0,0.5) !important; }
    /* Expander */
    .streamlit-expanderHeader { color: #00d4ff !important; }
    /* Text area & inputs */
    .stTextArea textarea, .stTextInput input {
        background: rgba(0, 0, 0, 0.5) !important;
        color: #e0e0e0 !important;
        border: 1px solid #333366 !important;
    }
    /* Select box */
    .stSelectbox > div > div {
        background: rgba(0,0,0,0.5) !important;
        color: #e0e0e0 !important;
        border: 1px solid #333366 !important;
    }
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0d0d1a; }
    ::-webkit-scrollbar-thumb { background: #333366; border-radius: 3px; }
    /* Dividers */
    hr { border-color: #333366; }
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(0,68,170,0.5), rgba(0,20,80,0.8));
        border: 1px solid #00d4ff;
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #00d4ff;
        margin-bottom: 0.5rem;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #9090cc;
    }
    .badge {
        display: inline-block;
        background: rgba(0,68,170,0.5);
        border: 1px solid #00d4ff;
        color: #00d4ff;
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-size: 0.8rem;
        margin: 0.2rem;
    }
    .feature-card {
        background: rgba(0,0,0,0.4);
        border: 1px solid #333366;
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        transition: border-color 0.2s;
    }
    .feature-card:hover { border-color: #00d4ff; }
    .plot-container {
        border: 1px solid #333366;
        border-radius: 10px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "audio_data" not in st.session_state:
    st.session_state.audio_data = None
if "audio_features" not in st.session_state:
    st.session_state.audio_features = None
if "audio_plots" not in st.session_state:
    st.session_state.audio_plots = None
if "ai_analysis" not in st.session_state:
    st.session_state.ai_analysis = None
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "ibm/granite-13b-chat-v2"


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:3rem;'>🎵</div>
        <div style='font-size:1.1rem; font-weight:700; color:#00d4ff;'>Audio Signal</div>
        <div style='font-size:0.9rem; color:#9090cc;'>Processing Agent</div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    # Model selector
    st.markdown("### 🤖 AI Model")
    models = list_available_models()
    model_names = [m["name"] for m in models]
    model_ids = [m["id"] for m in models]
    selected_idx = st.selectbox(
        "WatsonX Model",
        range(len(model_names)),
        format_func=lambda i: model_names[i],
        index=0,
        label_visibility="collapsed",
    )
    st.session_state.selected_model = model_ids[selected_idx]

    st.markdown("---")
    st.markdown("### ℹ️ Connection Info")
    st.markdown(f"""
    <div style='font-size:0.75rem; color:#9090cc; line-height:1.8;'>
    <b style='color:#00d4ff;'>URL:</b> us-south.ml.cloud.ibm.com<br>
    <b style='color:#00d4ff;'>Project:</b> 68d519d4...6c8<br>
    <b style='color:#00d4ff;'>Model:</b> {st.session_state.selected_model.split('/')[-1]}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎚️ Supported Formats")
    st.markdown("""
    <div style='font-size:0.8rem; color:#9090cc;'>
    WAV · MP3 · FLAC · OGG · AIFF · M4A · WebM
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    # Clear chat
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🔄 Reset Audio Analysis", use_container_width=True):
        st.session_state.audio_data = None
        st.session_state.audio_features = None
        st.session_state.audio_plots = None
        st.session_state.ai_analysis = None
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#555577; text-align:center;'>
    Powered by <b style='color:#00d4ff;'>IBM WatsonX AI</b>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Hero Banner
# ─────────────────────────────────────────────
st.markdown("""
<div class='hero-banner'>
    <div class='hero-title'>🎵 Audio Signal Processing Assistant</div>
    <div class='hero-subtitle'>Powered by IBM WatsonX AI — Analyze, Visualize & Understand Audio Signals</div>
    <br>
    <span class='badge'>🔬 DSP Analysis</span>
    <span class='badge'>🤖 AI Chat</span>
    <span class='badge'>📊 Visualizations</span>
    <span class='badge'>🎼 Feature Extraction</span>
    <span class='badge'>💡 Pipeline Suggestions</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Main Tabs
# ─────────────────────────────────────────────
tab_chat, tab_analyze, tab_pipeline, tab_about = st.tabs([
    "🤖 AI Chat", "📊 Audio Analysis", "⚙️ Pipeline Builder", "ℹ️ About"
])


# ══════════════════════════════════════════════
# TAB 1: AI CHAT
# ══════════════════════════════════════════════
with tab_chat:
    st.markdown("### 🤖 Chat with Your Audio AI Expert")
    st.markdown(
        "Ask anything about digital signal processing, audio analysis, Python audio libraries, "
        "spectral features, noise reduction, and more."
    )

    # Chat display area
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div style='text-align:center; padding:2rem; color:#555577;'>
                <div style='font-size:3rem;'>💬</div>
                <div>Start a conversation! Ask about FFT, MFCCs, spectrograms, noise reduction...</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for role, content in st.session_state.chat_history:
                if role == "user":
                    st.markdown(f"""
                    <div class='chat-message-user'>
                        <span style='color:#00d4ff; font-weight:600;'>👤 You</span><br>
                        {content}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Format code blocks in AI response
                    formatted = content.replace("\n", "<br>")
                    st.markdown(f"""
                    <div class='chat-message-ai'>
                        <span style='color:#ff9900; font-weight:600;'>🤖 WatsonX AI</span><br>
                        {formatted}
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("---")

    # Quick suggestions
    st.markdown("**💡 Quick Questions:**")
    cols_quick = st.columns(3)
    quick_questions = [
        "What is the MFCC and how is it used in audio analysis?",
        "Explain FFT and its applications in signal processing",
        "How do I remove background noise from audio using Python?",
        "What is the difference between STFT and CWT?",
        "How to detect tempo and beat in a music file with librosa?",
        "Explain mel spectrogram vs linear spectrogram",
    ]
    for i, q in enumerate(quick_questions):
        col = cols_quick[i % 3]
        with col:
            if st.button(q[:45] + "…" if len(q) > 45 else q, key=f"quick_{i}", use_container_width=True):
                st.session_state.chat_history.append(("user", q))
                with st.spinner("🤖 WatsonX AI is thinking..."):
                    response = ask_watsonx(
                        q,
                        chat_history=st.session_state.chat_history[:-1],
                        model_id=st.session_state.selected_model,
                    )
                st.session_state.chat_history.append(("assistant", response))
                st.rerun()

    # Input area
    st.markdown("---")
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_area(
            "Your question:",
            placeholder="Ask about DSP, audio features, Python code examples, signal processing techniques...",
            height=100,
            label_visibility="collapsed",
        )
        col_send, col_clear = st.columns([3, 1])
        with col_send:
            submitted = st.form_submit_button("📤 Send Message", use_container_width=True)
        with col_clear:
            if st.form_submit_button("🗑️ Clear", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    if submitted and user_input.strip():
        st.session_state.chat_history.append(("user", user_input.strip()))
        with st.spinner("🤖 WatsonX AI is processing your question..."):
            response = ask_watsonx(
                user_input.strip(),
                chat_history=st.session_state.chat_history[:-1],
                model_id=st.session_state.selected_model,
            )
        st.session_state.chat_history.append(("assistant", response))
        st.rerun()


# ══════════════════════════════════════════════
# TAB 2: AUDIO ANALYSIS
# ══════════════════════════════════════════════
with tab_analyze:
    st.markdown("### 📊 Audio Feature Extraction & Visualization")
    st.markdown(
        "Upload an audio file to extract DSP features and generate spectrograms, "
        "MFCCs, chroma maps, and FFT spectrum plots — analyzed by WatsonX AI."
    )

    upload_col, info_col = st.columns([1, 1])

    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload Audio File",
            type=list(["wav", "mp3", "flac", "ogg", "aiff", "aif", "m4a"]),
            help="Supported: WAV, MP3, FLAC, OGG, AIFF, M4A",
        )

        if uploaded_file is not None:
            st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")
            if st.button("🔬 Analyze Audio", type="primary", use_container_width=True):
                with st.spinner("⚙️ Extracting features and generating visualizations..."):
                    try:
                        file_bytes = uploaded_file.read()
                        suffix = "." + uploaded_file.name.rsplit(".", 1)[-1].lower()
                        tmp_path = save_temp_audio(file_bytes, suffix=suffix)
                        y, sr = load_audio(tmp_path)
                        features = extract_features(y, sr)
                        plots = generate_all_plots(y, sr)
                        ai_analysis = analyze_audio_features(features)
                        os.unlink(tmp_path)

                        st.session_state.audio_data = {"name": uploaded_file.name, "y": y, "sr": sr}
                        st.session_state.audio_features = features
                        st.session_state.audio_plots = plots
                        st.session_state.ai_analysis = ai_analysis
                        st.success("✅ Analysis complete!")
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")

    with info_col:
        if st.session_state.audio_features:
            f = st.session_state.audio_features
            st.markdown("#### 📈 Key Metrics")
            m1, m2 = st.columns(2)
            m1.metric("⏱ Duration", f"{f.get('duration_seconds', 0):.2f}s")
            m2.metric("🎚 Sample Rate", f"{f.get('sample_rate_hz', 0):,} Hz")
            m3, m4 = st.columns(2)
            m3.metric("🔊 RMS Energy", f"{f.get('rms_energy', 0):.4f}")
            m4.metric("🥁 Tempo", f"{f.get('estimated_tempo_bpm', 0):.1f} BPM")
            m5, m6 = st.columns(2)
            m5.metric("📡 Spectral Centroid", f"{f.get('spectral_centroid_mean_hz', 0):.0f} Hz")
            m6.metric("📢 Loudness", f"{f.get('loudness_db', 0):.1f} dB")
        else:
            st.markdown("""
            <div style='text-align:center; padding:2rem; color:#555577;'>
                <div style='font-size:3rem;'>📂</div>
                <div>Upload and analyze an audio file to see metrics here</div>
            </div>
            """, unsafe_allow_html=True)

    # ── AI Analysis ──
    if st.session_state.ai_analysis:
        st.markdown("---")
        with st.expander("🤖 WatsonX AI Analysis Report", expanded=True):
            st.markdown(st.session_state.ai_analysis)

    # ── Plots ──
    if st.session_state.audio_plots:
        st.markdown("---")
        st.markdown("#### 📉 Signal Visualizations")

        plot_tabs = st.tabs([
            "🌊 Waveform", "🌈 Mel Spectrogram", "🎛 MFCC",
            "📡 Spectral Features", "🎼 Chroma Map", "📊 FFT Spectrum"
        ])

        plot_keys = ["waveform", "spectrogram", "mfcc", "spectral_features", "chroma", "fft_spectrum"]
        plots = st.session_state.audio_plots

        for ptab, key in zip(plot_tabs, plot_keys):
            with ptab:
                if key in plots:
                    st.markdown(f"<div class='plot-container'>", unsafe_allow_html=True)
                    st.image(
                        f"data:image/png;base64,{plots[key]}",
                        use_container_width=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

    # ── Full feature table ──
    if st.session_state.audio_features:
        st.markdown("---")
        with st.expander("📋 Full Feature Table"):
            import pandas as pd
            feat_df = pd.DataFrame(
                [(k, f"{v:.6f}" if isinstance(v, float) else str(v))
                 for k, v in st.session_state.audio_features.items()],
                columns=["Feature", "Value"]
            )
            st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
# TAB 3: PIPELINE BUILDER
# ══════════════════════════════════════════════
with tab_pipeline:
    st.markdown("### ⚙️ AI-Powered Audio Processing Pipeline Builder")
    st.markdown(
        "Describe your audio processing task and WatsonX AI will generate a "
        "complete Python pipeline with step-by-step explanation."
    )

    task_col, result_col = st.columns([1, 1])

    with task_col:
        task_description = st.text_area(
            "📝 Describe your task:",
            placeholder=(
                "Example: I need to remove background noise from a voice recording, "
                "then extract MFCC features for speech recognition training..."
            ),
            height=150,
        )

        # Optional audio info
        with st.expander("🎚 Add Audio File Details (Optional)"):
            sr_input = st.number_input("Sample Rate (Hz)", value=22050, step=1000)
            dur_input = st.number_input("Duration (seconds)", value=0.0, step=1.0, format="%.1f")
            ch_input = st.selectbox("Channels", ["Mono", "Stereo", "Multi-channel"])

        # Template tasks
        st.markdown("**🚀 Template Tasks:**")
        templates = [
            "Denoise a noisy speech recording and normalize volume",
            "Extract MFCC features for music genre classification",
            "Detect and separate harmonic and percussive components",
            "Implement real-time beat detection for music",
            "Build a voice activity detection (VAD) pipeline",
            "Perform pitch shifting without time stretching",
        ]
        for i, t in enumerate(templates):
            if st.button(f"📌 {t}", key=f"tmpl_{i}", use_container_width=True):
                task_description = t

        if st.button("🤖 Generate Pipeline", type="primary", use_container_width=True):
            if task_description.strip():
                audio_info = {}
                if sr_input:
                    audio_info["sample_rate"] = f"{sr_input} Hz"
                if dur_input > 0:
                    audio_info["duration"] = f"{dur_input:.1f}s"
                if ch_input:
                    audio_info["channels"] = ch_input

                with st.spinner("🤖 WatsonX AI is generating your pipeline..."):
                    pipeline = suggest_processing_pipeline(
                        task_description,
                        audio_info=audio_info if audio_info else None,
                    )
                st.session_state["pipeline_result"] = pipeline
            else:
                st.warning("⚠️ Please describe your task first.")

    with result_col:
        if "pipeline_result" in st.session_state and st.session_state["pipeline_result"]:
            st.markdown("#### 💡 Generated Pipeline")
            pipeline_text = st.session_state["pipeline_result"]

            # Try to separate code blocks
            if "```" in pipeline_text:
                parts = pipeline_text.split("```")
                for i, part in enumerate(parts):
                    if i % 2 == 0:
                        if part.strip():
                            st.markdown(part)
                    else:
                        lang = "python"
                        lines = part.split("\n")
                        if lines[0].strip() in ["python", "py", "bash", "sh"]:
                            lang = lines[0].strip()
                            part = "\n".join(lines[1:])
                        st.code(part.strip(), language=lang)
            else:
                st.markdown(pipeline_text)

            # Copy button
            st.download_button(
                "⬇️ Download Pipeline as .py",
                data=pipeline_text,
                file_name="audio_pipeline.py",
                mime="text/plain",
                use_container_width=True,
            )
        else:
            st.markdown("""
            <div style='text-align:center; padding:3rem; color:#555577;'>
                <div style='font-size:3rem;'>⚙️</div>
                <div>Your generated pipeline will appear here</div>
                <br>
                <div style='font-size:0.85rem;'>
                    Describe your audio task on the left and click <b>Generate Pipeline</b>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 4: ABOUT
# ══════════════════════════════════════════════
with tab_about:
    st.markdown("### ℹ️ About Audio Signal Processing Assistant Agent")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("""
        <div class='feature-card'>
            <h4>🎯 What This App Does</h4>
            <p style='color:#c0c0cc; font-size:0.9rem;'>
            This application combines <b>Digital Signal Processing (DSP)</b> with
            <b>IBM WatsonX AI</b> to provide an intelligent audio analysis and
            consultation platform.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='feature-card'>
            <h4>🔬 Signal Processing Features</h4>
            <ul style='color:#c0c0cc; font-size:0.9rem;'>
                <li>Waveform visualization</li>
                <li>Mel Spectrogram (power & time-frequency)</li>
                <li>MFCC (Mel-Frequency Cepstral Coefficients)</li>
                <li>Spectral Centroid, Bandwidth & Rolloff</li>
                <li>Chroma Feature Maps</li>
                <li>FFT Frequency Spectrum</li>
                <li>Zero Crossing Rate, RMS Energy</li>
                <li>Harmonic/Percussive Separation Ratio</li>
                <li>Tempo/BPM Estimation</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='feature-card'>
            <h4>🤖 WatsonX AI Capabilities</h4>
            <ul style='color:#c0c0cc; font-size:0.9rem;'>
                <li>Conversational DSP expert assistant</li>
                <li>Automated audio feature analysis</li>
                <li>Python code pipeline generation</li>
                <li>Multi-turn conversation support</li>
                <li>Multiple IBM foundation models</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='feature-card'>
            <h4>🛠️ Technology Stack</h4>
            <ul style='color:#c0c0cc; font-size:0.9rem;'>
                <li><b style='color:#00d4ff;'>IBM WatsonX AI</b> — Foundation Models</li>
                <li><b style='color:#00d4ff;'>Streamlit</b> — Interactive UI</li>
                <li><b style='color:#00d4ff;'>Flask</b> — REST API Backend</li>
                <li><b style='color:#00d4ff;'>Librosa</b> — Audio Analysis</li>
                <li><b style='color:#00d4ff;'>SciPy</b> — Signal Processing</li>
                <li><b style='color:#00d4ff;'>Matplotlib</b> — Visualizations</li>
                <li><b style='color:#00d4ff;'>NumPy</b> — Numerical Computing</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; padding:1rem;'>
        <div style='font-size:0.9rem; color:#9090cc;'>
            🎵 <b style='color:#00d4ff;'>Audio Signal Processing Assistant Agent</b>
            &nbsp;|&nbsp; Powered by IBM WatsonX AI
        </div>
        <div style='font-size:0.75rem; color:#555577; margin-top:0.5rem;'>
            IBM WatsonX Project: see config.env
            &nbsp;|&nbsp; Region: us-south.ml.cloud.ibm.com
        </div>
    </div>
    """, unsafe_allow_html=True)
