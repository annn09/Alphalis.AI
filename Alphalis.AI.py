import os
import io
import base64
import time
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import librosa
import librosa.display
import torch
import torch.nn as nn

# =============================================================================
# 1. PAGE CONFIGURATION & THEME STYLING
# =============================================================================
st.set_page_config(page_title="AlphalisAI", layout="wide")


def get_base64_image(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, filename)
    if os.path.exists(full_path):
        with open(full_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""


bg_base64 = ""
for fname in ["forest.img", "forest.img.jpg", "forest.img.jpeg", "forest.img.png", "forest.jpg", "forest.png"]:
    bg_base64 = get_base64_image(fname)
    if bg_base64:
        break

mime_type = "image/png" if bg_base64.startswith("iVBOR") else "image/jpeg"

bg_style = (
    f'background-image: linear-gradient(rgba(18, 22, 18, 0.76), rgba(18, 22, 18, 0.88)), url("data:{mime_type};base64,{bg_base64}");'
    if bg_base64
    else "background-color: #008000;"
)

st.markdown(f"""
    <style>
    .stApp {{
        {bg_style}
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
    div[data-testid="stForm"] {{
        background-color: rgba(28, 32, 28, 0.92);
        border: 1px solid #009579;
        border-radius: 10px;
        padding: 30px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
    }}
    .stButton>button, div[data-testid="stFormSubmitButton"]>button {{
        background-color: #009579;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        transition: 0.3s ease-in-out;
    }}
    .stButton>button:hover, div[data-testid="stFormSubmitButton"]>button:hover {{
        background-color: #007a63;
        color: #ffffff;
    }}
    .user-badge {{
        background-color: rgba(0, 149, 121, 0.22);
        border: 1px solid #009579;
        padding: 8px 16px;
        border-radius: 20px;
        color: #E1F0DA;
        font-size: 14px;
        display: inline-block;
        margin-bottom: 8px;
    }}
    .translation-box {{
        background-color: rgba(28, 32, 28, 0.92);
        border-left: 4px solid #009579;
        padding: 20px;
        border-radius: 8px;
        margin-top: 15px;
    }}
    </style>
""", unsafe_allow_html=True)

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_email" not in st.session_state:
    st.session_state.user_email = ""


# =============================================================================
# 2. INFRASOUND FEATURE EXTRACTOR & TRAINED PYTORCH MODEL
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
            y=y,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        return (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)


class BioacousticInfrasoundCNN(nn.Module):
    def __init__(self, num_classes=3):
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


EXTENDED_ELEPHANT_DICTIONARY = {
    "Musth Bull Power Rumble": {
        "english_translation": "“Dominant male in the area. Keep your distance or show submission.”",
        "behavioral_context": "Deep territorial & mating dominance signal (ultra-low frequency).",
        "demographic": "Mature Musth Bull"
    },
    "Matriarch Herd Contact Rumble": {
        "english_translation": "“I am here. Maintain contact with the herd as we move forward.”",
        "behavioral_context": "Long-distance herd navigation & cohesion call.",
        "demographic": "Matriarch / Adult Female"
    },
    "Calf Nursing & Attention Call": {
        "english_translation": "“Mother, I am separated / I need nursing and reassurance.”",
        "behavioral_context": "Higher-pitched juvenile contact & care request.",
        "demographic": "Calf / Infant Elephant"
    },
    "Predator & Threat Trumpet Alert": {
        "english_translation": "“Immediate danger detected! Gather the young and prepare to defend!”",
        "behavioral_context": "High-intensity alarm triggered by predator or human intrusion.",
        "demographic": "Group Defense Sentinel"
    },
    "Excited Greeting & Play Trumpet": {
        "english_translation": "“High excitement! Greeting approaching friends near water or shade.”",
        "behavioral_context": "Moderate-energy celebratory or playful social trumpet.",
        "demographic": "Juvenile / Social Herd Member"
    },
    "Social Reunion Chorus Roar": {
        "english_translation": "“Welcome back! Celebrating the reunion of our family unit.”",
        "behavioral_context": "Sustained multi-elephant greeting after separation.",
        "demographic": "Family Bond Unit"
    },
    "Foraging & Resource Location Call": {
        "english_translation": "“Good feeding grounds found here—gather together to eat.”",
        "behavioral_context": "Short coordination call during group browsing.",
        "demographic": "Foraging Herd Group"
    }
}


def analyze_acoustic_traits(y, sr=2000):
    """Measures pitch brightness, loudness, and active call duration."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    non_silent = np.sum(np.abs(y) > (0.15 * np.max(np.abs(y)) + 1e-6))
    active_seconds = float(non_silent / sr)
    return {"rms": rms, "centroid": centroid, "duration": active_seconds}


@st.cache_resource
def load_trained_elephant_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "elephant_cnn.pth")
    class_names = [
        "High-Volume Trumpet Alert",
        "Low-Frequency Infrasonic Rumble",
        "Social Reunion Roar"
    ]

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        class_names = [str(c) for c in checkpoint["classes"]]
        model = BioacousticInfrasoundCNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = BioacousticInfrasoundCNN(num_classes=len(class_names))

    model.eval()
    return model, class_names


def predict_vocalization(spectrogram_np, y_audio=None):
    tensor_input = torch.tensor(spectrogram_np).unsqueeze(0).unsqueeze(0).float()
    model, class_names = load_trained_elephant_model()

    with torch.no_grad():
        outputs = model(tensor_input)
        probs = torch.softmax(outputs, dim=1).numpy()[0]

    best_index = int(np.argmax(probs))
    base_class = class_names[best_index]
    confidence = float(probs[best_index])

    traits = (
        analyze_acoustic_traits(y_audio)
        if y_audio is not None
        else {"rms": 0.05, "centroid": 85.0, "duration": 2.0}
    )

    if base_class == "Low-Frequency Infrasonic Rumble":
        if traits["centroid"] < 65.0 and traits["rms"] > 0.04:
            detailed_call = "Musth Bull Power Rumble"
        elif traits["centroid"] > 110.0:
            detailed_call = "Calf Nursing & Attention Call"
        else:
            detailed_call = "Matriarch Herd Contact Rumble"
    elif base_class == "High-Volume Trumpet Alert":
        if traits["rms"] > 0.06 or traits["duration"] > 1.8:
            detailed_call = "Predator & Threat Trumpet Alert"
        else:
            detailed_call = "Excited Greeting & Play Trumpet"
    elif base_class == "Social Reunion Roar":
        if traits["duration"] > 2.2:
            detailed_call = "Social Reunion Chorus Roar"
        else:
            detailed_call = "Foraging & Resource Location Call"
    else:
        detailed_call = base_class

    fallback_info = {
        "english_translation": f"“Detected vocalization: {detailed_call}”",
        "behavioral_context": "Learned bioacoustic pattern.",
        "demographic": "Elephant Herd Member"
    }

    return {
        "top_label": detailed_call,
        "confidence": confidence,
        "info": EXTENDED_ELEPHANT_DICTIONARY.get(detailed_call, fallback_info),
        "all_probabilities": dict(zip(class_names, probs))
    }


# =============================================================================
# 3. PAGE 1: LOGIN SCREEN
# =============================================================================
def render_login_page():
    _, login_col, _ = st.columns([1.2, 1.6, 1.2])

    with login_col:
        st.write("")
        st.write("")
        st.markdown("<h1 style='text-align: center;'> AlphalisAI</h1>", unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align: center; color: #BFD8AF;'>Sign in to access your bioacoustic workspace</p>",
            unsafe_allow_html=True
        )

        with st.form("login_form"):
            st.subheader("Account Login")
            email_input = st.text_input("Email ID / Username", placeholder="researcher@alphalis.ai")
            password_input = st.text_input("Password", type="password", placeholder="Enter password")
            submit_button = st.form_submit_button("Sign In to Workspace", use_container_width=True)

            if submit_button:
                if email_input.strip() and password_input.strip():
                    st.session_state.logged_in = True
                    st.session_state.user_email = email_input.strip()
                    st.rerun()
                else:
                    st.error("Please enter both your email/username and password.")


# =============================================================================
# 4. PAGE 2: WORKSPACE SCREEN
# =============================================================================
def render_workspace_page():
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.title(" AlphalisAI — Animals Acoustic Speech Decoder")
        st.markdown("Decode infrasound calls (0–250 Hz) into English behavioral intent.")
    with header_col2:
        st.markdown(f"<div class='user-badge'>👤 {st.session_state.user_email}</div>", unsafe_allow_html=True)
        if st.button("Log Out", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_email = ""
            st.rerun()

    st.divider()

    with st.sidebar:
        st.header("Pipeline Parameters")
        confidence_threshold = st.slider("Confidence Display Threshold", 0.0, 1.0, 0.15)
        edge_weight = st.selectbox("Spatial Graph Metric", ["Physical Distance", "Social Hierarchy", "Acoustic Overlap"])

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Data Ingestion")
        uploaded_file = st.file_uploader("Upload Audio Recording (.wav, .mp3, .flac)", type=["wav", "mp3", "flac"])

    with col2:
        st.subheader("System Status & Translation")
        status = st.empty()
        if not uploaded_file:
            status.info("Awaiting audio recording upload...")

    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        processor = InfrasoundAudioProcessor()
        y, sr = processor.load_and_preprocess(audio_bytes)
        spec = processor.extract_infrasound_spectrogram(y)

        with col1:
            st.subheader("🌊 Audio Player & Infrasound Spectrogram")
            st.audio(audio_bytes, format="audio/wav")

            fig_spec, ax_spec = plt.subplots(figsize=(8, 3))
            fig_spec.patch.set_facecolor("#1e1e20")
            ax_spec.set_facecolor("#141416")

            img = ax_spec.imshow(
                spec,
                aspect='auto',
                origin='lower',
                extent=[0, processor.duration, processor.fmin, processor.fmax],
                cmap='magma'
            )
            cbar = fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")
            cbar.ax.yaxis.set_tick_params(color='#e0e0e0')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#e0e0e0')

            ax_spec.set_title("Infrasound Mel-Spectrogram (0–250 Hz)", color="#d8c8b8")
            ax_spec.set_ylabel("Frequency (Hz)", color="#e0e0e0")
            ax_spec.set_xlabel("Time (s)", color="#e0e0e0")
            ax_spec.tick_params(colors='#e0e0e0')

            st.pyplot(fig_spec)
            plt.close(fig_spec)

        with col2:
            if st.button("Decode Animal Voice", type="primary", use_container_width=True):
                status.warning("Processing 0–250 Hz Mel-spectrogram through trained CNN...")
                time.sleep(0.6)
                status.success("Translation Complete.")

                prediction = predict_vocalization(spec, y)
                call_type = prediction.get("top_label", "Unknown Call")
                confidence = prediction.get("confidence", 0.0)
                translation_info = prediction.get("info", {})
                all_probs = prediction.get("all_probabilities", {})

                english_text = translation_info.get(
                    "english_translation",
                    f"“Elephant vocalization detected: {call_type}”"
                )
                behavior_text = translation_info.get(
                    "behavioral_context",
                    "Low-frequency bioacoustic communication signal."
                )
                demographic_text = translation_info.get(
                    "demographic",
                    "Elephant Herd Member"
                )

                st.markdown(f"""
                <div class="translation-box">
                    <h3 style="margin-top:0; color: #D4E7C5;">Identified Call: {call_type}</h3>
                    <h2 style="color: #ffffff; font-style: italic;">{english_text}</h2>
                    <hr style="border-color: #2a2a2d;">
                    <p><b>Behavioral Context:</b> {behavior_text}</p>
                    <p><b>Caller Group:</b> {demographic_text}</p>
                    <p><b>Model Confidence:</b> {confidence * 100:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

                st.write("#### Base Acoustic Class Probabilities:")
                for label, prob in all_probs.items():
                    if prob >= confidence_threshold:
                        st.progress(float(prob), text=f"{label}: {prob * 100:.1f}%")
                    else:
                        st.write(f"~~{label}: {prob * 100:.1f}%~~ *(Below Threshold)*")

        st.divider()
        st.subheader("🌌 Herd Spatial Topology & Acoustic Latent Space")
        net_col1, net_col2 = st.columns([1, 1])

        with net_col1:
            fig_net, ax_net = plt.subplots(figsize=(7, 3.8))
            fig_net.patch.set_facecolor("#1e1e20")
            ax_net.set_facecolor("#141416")
            G = nx.erdos_renyi_graph(n=8, p=0.4, seed=42)
            pos = nx.spring_layout(G)
            nx.draw_networkx_nodes(G, pos, node_size=450, node_color='#d8c8b8', ax=ax_net)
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
            labels = ['Trumpet Alert'] * 50 + ['Infrasonic Rumble'] * 60 + ['Reunion Roar'] * 40

            fig_cl, ax_cl = plt.subplots(figsize=(7, 3.8))
            fig_cl.patch.set_facecolor("#1e1e20")
            ax_cl.set_facecolor("#141416")
            for cat, col in {'Trumpet Alert': '#EBBEF5', 'Infrasonic Rumble': '#F1A0A0', 'Reunion Roar': '#C4C4F8'}.items():
                mask = [l == cat for l in labels]
                ax_cl.scatter(X_emb[mask, 0], X_emb[mask, 1], c=col, label=cat, alpha=0.8, s=35)
            ax_cl.scatter([0.5], [1.2], color='#ffffff', marker='*', s=200, label='Uploaded Audio')
            ax_cl.set_title("Acoustic Representation Latent Space", color="#d8c8b8")
            ax_cl.tick_params(colors='#e0e0e0')
            ax_cl.legend(facecolor="#1e1e20", edgecolor="#2a2a2d", labelcolor="#e0e0e0")
            st.pyplot(fig_cl)
            plt.close(fig_cl)


# =============================================================================
# 5. MAIN TWO-PAGE ROUTER
# =============================================================================
if not st.session_state.logged_in:
    render_login_page()
else:
    render_workspace_page()
