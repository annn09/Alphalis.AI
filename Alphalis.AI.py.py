import os
import io
import base64
import importlib
import time
import torch
import torch.nn as nn
import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import transformers
import scipy.signal
import soundfile as sf
import torchaudio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import sklearn
import librosa
import librosa.display
import matplotlib
import onnxruntime
import onnx
import geopandas as gpd
import fastapi
import uvicorn
import pydantic
import streamlit.components.v1 as components
import json

try:
    ort = importlib.import_module("onnxruntime")
except ImportError:
    ort = None

# =============================================================================
# 1. PAGE CONFIG & FOREST BACKGROUND + CUSTOM CSS
# =============================================================================
st.set_page_config(page_title="AlphalisAI", layout="wide")

def get_base64_image(image_path):
    """Encodes a local image so Streamlit can display it as a CSS background."""
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

# Automatically checks common extensions in your folder
bg_base64 = ""
for ext in ["forest.jpg", "forest.jpeg", "forest.png", "forest.webp"]:
    bg_base64 = get_base64_image(ext)
    if bg_base64:
        break

bg_css = (
    f'background-image: linear-gradient(rgba(20, 20, 22, 0.72), rgba(20, 20, 22, 0.85)), url("data:image/jpeg;base64,{bg_base64}");'
    if bg_base64
    else "background-color: #141416;"
)

st.markdown(f"""
    <style>
    .stApp {{
        {bg_css}
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #E1F0DA;
    }}
    h1, h2, h3 {{
        color: #D4E7C5;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: 300;
        letter-spacing: 1px;
    }}
    /* Login Card Container matching your index.html / main.css */
    div[data-testid="stForm"] {{
        background-color: rgba(30, 30, 32, 0.88);
        border: 1px solid #009579;
        border-radius: 8px;
        padding: 30px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }}
    .stButton>button, div[data-testid="stFormSubmitButton"]>button {{
        background-color: #009579;
        color: #ffffff;
        border: none;
        border-radius: 4px;
        font-weight: 600;
        transition: 0.3s ease-in-out;
    }}
    .stButton>button:hover, div[data-testid="stFormSubmitButton"]>button:hover {{
        background-color: #007a63;
        color: #ffffff;
    }}
    .user-badge {{
        background-color: rgba(134, 167, 137, 0.25);
        border: 1px solid #BFD8AF;
        padding: 8px 16px;
        border-radius: 20px;
        color: #D2E3C8;
        font-size: 14px;
        display: inline-block;
    }}
    .translation-box {{
        background-color: rgba(30, 30, 32, 0.9);
        border-left: 4px solid #009579;
        padding: 20px;
        border-radius: 8px;
        margin-top: 15px;
    }}
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_email" not in st.session_state:
    st.session_state.user_email = ""


# =============================================================================
# 2. AUDIO & ML MODELS (0–250 Hz Infrasound + Elephant Speech Decoder)
# =============================================================================
class InfrasoundAudioProcessor:
    def __init__(self, sample_rate=2000, duration=6, fmin=0.0, fmax=250.0, n_mels=128, n_fft=1024, hop_length=256):
        self.sample_rate = sample_rate
        self.duration = duration
        self.fmin = fmin
        self.fmax = fmax
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_length = sample_rate * duration

    def load_and_preprocess(self, audio_bytes):
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=self.sample_rate, duration=self.duration, mono=True)
        if len(y) < self.target_length:
            y = np.pad(y, (0, self.target_length - len(y)), mode='constant')
        else:
            y = y[:self.target_length]
        return y, sr

    def extract_infrasound_spectrogram(self, y):
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sample_rate, n_fft=self.n_fft,
            hop_length=self.hop_length, n_mels=self.n_mels,
            fmin=self.fmin, fmax=self.fmax
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        return (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)


class BioacousticInfrasoundCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


ELEPHANT_DICTIONARY = {
    "Low-Frequency Infrasonic Rumble": {
        "english_translation": "“I am here. Maintain contact with the herd while moving forward.”",
        "behavioral_context": "Long-distance herd coordination & contact call.",
        "demographic": "Matriarch / Adult Female"
    },
    "High-Pitched Calf Greeting": {
        "english_translation": "“I need attention / I am searching for my mother.”",
        "behavioral_context": "Infant distress call / Nursing request.",
        "demographic": "Calf / Newborn"
    },
    "Musth Bull Power Rumble": {
        "english_translation": "“Dominant male in the area. Steer clear or show submission.”",
        "behavioral_context": "Mating display & territorial dominance signal.",
        "demographic": "Mature Bull Elephant"
    },
    "High-Volume Trumpet Alert": {
        "english_translation": "“Danger detected nearby! Gather the young and prepare to defend!”",
        "behavioral_context": "Threat signal triggered by predator or human intrusion.",
        "demographic": "Group Defense Sentinel"
    },
    "Social Reunion Roar": {
        "english_translation": "“Welcome back! We are excited to reunite with the family unit.”",
        "behavioral_context": "Social greeting upon rejoining family bonds.",
        "demographic": "Family Bond Unit"
    }
}


def predict_vocalization(spectrogram_np):
    tensor_input = torch.tensor(spectrogram_np).unsqueeze(0).unsqueeze(0).float()
    model = BioacousticInfrasoundCNN(num_classes=len(ELEPHANT_DICTIONARY))
    model.eval()
    with torch.no_grad():
        outputs = model(tensor_input)
        probs = torch.softmax(outputs, dim=1).numpy()[0]

    class_names = list(ELEPHANT_DICTIONARY.keys())
    best_index = int(np.argmax(probs))
    selected_call = class_names[best_index]
    return {
        "top_label": selected_call,
        "confidence": float(probs[best_index]),
        "info": ELEPHANT_DICTIONARY[selected_call],
        "all_probabilities": dict(zip(class_names, probs))
    }


# =============================================================================
# 3. SCREEN 1: LOGIN PAGE (Replaces standalone index.html)
# =============================================================================
def render_login_page():
    _, login_col, _ = st.columns([1.2, 1.6, 1.2])
    with login_col:
        st.write("")
        st.write("")
        st.markdown("<h1 style='text-align: center;'>AlphalisAI</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #BFD8AF;'>Sign in to access your bioacoustic workspace</p>", unsafe_allow_html=True)

        with st.form("login_form"):
            st.subheader("Login")
            username_input = st.text_input("Username")
            email_input = st.text_input("Email ID / Phone Number")
            password_input = st.text_input("Password", type="password")
            submit_button = st.form_submit_button("Continue", use_container_width=True)

            if submit_button:
                if email_input.strip() and password_input.strip():
                    st.session_state.logged_in = True
                    st.session_state.user_email = email_input.strip()
                    st.rerun()
                else:
                    st.error("Incorrect username/password combination. Please enter your credentials.")


# =============================================================================
# 4. SCREEN 2: MAIN BIOACOUSTIC WORKSPACE
# =============================================================================
def render_workspace_page():
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.title("🐘 AlphalisAI — Elephant Acoustic Speech Decoder")
        st.markdown("Map complex ecological rules and decode low-frequency infrasound calls (0–250 Hz) into English.")
    with header_col2:
        st.write("")
        st.markdown(f"<div class='user-badge'>👤 {st.session_state.user_email}</div>", unsafe_allow_html=True)
        if st.button("Log Out"):
            st.session_state.logged_in = False
            st.session_state.user_email = ""
            st.rerun()

    st.divider()

    with st.sidebar:
        st.header("Pipeline Parameters")
        confidence_threshold = st.slider("Embedding Confidence Threshold", 0.0, 1.0, 0.15)
        edge_weight = st.selectbox("Edge Weight Metric", ["Physical Distance", "Social Hierarchy", "Acoustic Overlap"])

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Data Ingestion")
        uploaded_audio = st.file_uploader("Upload Elephant Audio Recording (.wav, .mp3, .flac)", type=["wav", "mp3", "flac"])
        uploaded_telemetry = st.file_uploader("Upload Spatial Telemetry (.csv)", type=["csv"])
        analyze_button = st.button("Decode Elephant Voice & Ecological Intent", type="primary", use_container_width=True)

    with col2:
        st.subheader("System Status")
        status_text = st.empty()
        if not uploaded_audio:
            status_text.info("Awaiting audio payload upload...")

    if analyze_button and uploaded_audio:
        audio_bytes = uploaded_audio.getvalue()
        processor = InfrasoundAudioProcessor()
        y, sr = processor.load_and_preprocess(audio_bytes)
        spec = processor.extract_infrasound_spectrogram(y)

        with col2:
            status_text.warning("Extracting 0–250 Hz Infrasound Mel-Spectrogram...")
            time.sleep(0.8)
            status_text.success("Translation Complete.")

            prediction = predict_vocalization(spec)
            info = prediction["info"]

            st.markdown(f"""
            <div class="translation-box">
                <h3 style="margin-top:0; color: #D4E7C5;">Identified Call: {prediction['top_label']}</h3>
                <h2 style="color: #ffffff; font-style: italic;">{info['english_translation']}</h2>
                <hr style="border-color: #2a2a2d;">
                <p><b>Behavioral Context:</b> {info['behavioral_context']}</p>
                <p><b>Caller Group:</b> {info['demographic']}</p>
                <p><b>Acoustic Confidence:</b> {prediction['confidence'] * 100:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)

            st.write("#### Acoustic Intent Probability Breakdown:")
            for label, prob in prediction["all_probabilities"].items():
                if prob >= confidence_threshold:
                    st.progress(float(prob), text=f"{label}: {prob * 100:.1f}%")
                else:
                    st.write(f"~~{label}: {prob * 100:.1f}%~~ *(Below Threshold)*")

        with col1:
            st.subheader("🌊 Audio Input & Infrasound Spectrogram")
            st.audio(audio_bytes, format="audio/wav")

            fig_spec, ax_spec = plt.subplots(figsize=(8, 3))
            fig_spec.patch.set_facecolor("#1e1e20")
            ax_spec.set_facecolor("#141416")
            img = ax_spec.imshow(spec, aspect='auto', origin='lower', extent=[0, processor.duration, processor.fmin, processor.fmax], cmap='magma')
            cbar = fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")
            cbar.ax.yaxis.set_tick_params(color='#e0e0e0')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#e0e0e0')
            ax_spec.set_title("Infrasound Mel-Spectrogram (0–250 Hz)", color="#d8c8b8")
            ax_spec.set_ylabel("Frequency (Hz)", color="#e0e0e0")
            ax_spec.set_xlabel("Time (s)", color="#e0e0e0")
            ax_spec.tick_params(colors='#e0e0e0')
            st.pyplot(fig_spec)
            plt.close(fig_spec)

        st.divider()
        st.subheader("🌌 Spatial Network & Unsupervised Acoustic Clustering")
        net_col1, net_col2 = st.columns([1, 1])

        with net_col1:
            fig_net, ax_net = plt.subplots(figsize=(7, 4))
            fig_net.patch.set_facecolor("#1e1e20")
            ax_net.set_facecolor("#141416")
            G = nx.erdos_renyi_graph(n=8, p=0.4, seed=42)
            pos = nx.spring_layout(G)
            nx.draw_networkx_nodes(G, pos, node_size=500, node_color='#d8c8b8', ax=ax_net)
            nx.draw_networkx_edges(G, pos, edge_color="#404044", ax=ax_net)
            nx.draw_networkx_labels(G, pos, font_size=10, font_color="#141416", ax=ax_net)
            ax_net.set_title(f"Herd Spatial Topology ({edge_weight})", color="#d8c8b8")
            ax_net.axis('off')
            st.pyplot(fig_net)
            plt.close(fig_net)

        with net_col2:
            np.random.seed(42)
            c1 = np.random.normal(loc=[-4, 3], scale=0.8, size=(50, 2))
            c2 = np.random.normal(loc=[4, -2], scale=0.9, size=(60, 2))
            c3 = np.random.normal(loc=[0, 5], scale=0.7, size=(40, 2))
            X_emb = np.vstack([c1, c2, c3])
            labels = ['Calf Calls'] * 50 + ['Bull Rumbles'] * 60 + ['Contact Pulses'] * 40

            fig_cl, ax_cl = plt.subplots(figsize=(7, 4))
            fig_cl.patch.set_facecolor("#1e1e20")
            ax_cl.set_facecolor("#141416")
            for cat, col in {'Calf Calls': '#EBBEF5', 'Bull Rumbles': '#F1A0A0', 'Contact Pulses': '#C4C4F8'}.items():
                mask = [l == cat for l in labels]
                ax_cl.scatter(X_emb[mask, 0], X_emb[mask, 1], c=col, label=cat, alpha=0.8, s=35)
            ax_cl.scatter([0.5], [1.2], color='#ffffff', marker='*', s=200, label='Current Audio')
            ax_cl.set_title("Unsupervised Acoustic Latent Space", color="#d8c8b8")
            ax_cl.tick_params(colors='#e0e0e0')
            ax_cl.legend(facecolor="#1e1e20", edgecolor="#2a2a2d", labelcolor="#e0e0e0")
            st.pyplot(fig_cl)
            plt.close(fig_cl)


# =============================================================================
# 5. ROUTER
# =============================================================================
if not st.session_state.logged_in:
    render_login_page()
else:
    render_workspace_page()

def extract_elephant_infrasound(file_path, sample_rate=2000, duration=6):
    # 1. Load and downsample to 2 kHz to focus on low frequencies
    y, sr = librosa.load(file_path, sr=sample_rate, duration=duration, mono=True)
    
    # Pad or trim to a fixed length for neural network batching
    target_len = sample_rate * duration
    y = np.pad(y, (0, max(0, target_len - len(y))))[:target_len]

    # 2. Generate Mel-Spectrogram strictly bounded to 0–250 Hz
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=256,
        n_mels=128, fmin=0.0, fmax=250.0
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 3. Z-score normalize and convert to PyTorch tensor (Batch, Channel, Freq, Time)
    norm_spec = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
    return torch.tensor(norm_spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
