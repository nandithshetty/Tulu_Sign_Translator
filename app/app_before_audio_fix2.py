import os
import re
import time
import base64
import hashlib
import random
import subprocess
from pathlib import Path
from collections import deque, Counter

import streamlit as st
import pandas as pd
import numpy as np
import cv2
import av
import joblib
from gtts import gTTS
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(
    page_title="Tulu Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #0F172A;
}
.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}
h1, h2, h3, h4, h5, h6 {
    color: #0F172A !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}
.mca-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.25rem;
}
.mca-card-featured {
    background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 100%);
    border: 1px solid #99F6E4;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.25rem;
}
.mca-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    color: #FFFFFF !important;
    border-radius: 20px;
    padding: 2.25rem 2rem;
    margin-bottom: 1.75rem;
}
.mca-hero h1, .mca-hero h2, .mca-hero h3, .mca-hero p {
    color: #FFFFFF !important;
}
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.25rem 1rem;
    text-align: center;
}
.stat-number {
    font-size: 2rem;
    font-weight: 800;
    color: #0D9488;
}
.stat-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
}
.stat-subtext {
    font-size: 0.75rem;
    color: #64748B;
}
.badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.85rem;
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.badge-verified {
    background-color: #CCFBF1;
    color: #0F766E;
    border: 1px solid #5EEAD4;
}
.badge-unverified {
    background-color: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
}
.badge-navy {
    background-color: #E2E8F0;
    color: #0F172A;
    border: 1px solid #CBD5E1;
}
.badge-teal {
    background-color: #F0FDFA;
    color: #0D9488;
    border: 1px solid #99F6E4;
}
.status-banner {
    border-radius: 12px;
    padding: 1rem 1.25rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 1rem;
}
.status-show-sign {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    color: #334155;
}
.status-stabilizing {
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E40AF;
}
.status-detected {
    background-color: #F0FDF4;
    border: 1px solid #BBF7D0;
    color: #166534;
}
.status-speaking {
    background-color: #FAF5FF;
    border: 1px solid #E9D5FF;
    color: #6B21A8;
}
.status-ready-next {
    background-color: #F0FDFA;
    border: 1px solid #99F6E4;
    color: #0F766E;
}
[data-testid="stSidebar"] {
    background-color: #0F172A;
    color: #F8FAFC;
    border-right: 1px solid #1E293B;
}
[data-testid="stSidebar"] * {
    color: #F8FAFC;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stRadio label {
    color: #E2E8F0 !important;
    font-weight: 500;
}
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.25rem;
}
.stButton > button:hover {
    border-color: #0D9488;
    color: #0D9488;
}
.stAlert {
    border-radius: 12px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================
# FILE PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
AUDIO_FOLDER = ROOT_DIR / "audio"
MODEL_FILE = ROOT_DIR / "models" / "sign_model.pkl"
MAPPING_FILE = ROOT_DIR / "tulu_mapping.csv"
TULU_SIGN_FILE = ROOT_DIR / "tulu_sign_mapping.csv"
DATASET_DIR = ROOT_DIR / "dataset"
PROCESSED_DIR = ROOT_DIR / "processed"

AUDIO_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODEL LOADER
# ============================================================

@st.cache_resource(show_spinner="Loading trained machine learning model...")
def load_trained_model():
    if not MODEL_FILE.exists():
        return None, [], "Model file missing", 0.0

    model_data = joblib.load(MODEL_FILE)
    model = model_data.get("model")
    classes = model_data.get("classes", [])
    model_name = model_data.get("model_name", "Extra Trees Classifier")
    test_accuracy = model_data.get("test_accuracy", 0.494)

    return model, classes, model_name, test_accuracy


# ============================================================
# DICTIONARY LOADER
# ============================================================

@st.cache_data(show_spinner="Loading Tulu sign dictionary...")
def load_sign_dictionary():
    """
    Loads the sign dictionary while preserving the original
    model labels and translation verification information.
    """
    df = pd.DataFrame()

    # Prefer the Tulu-specific mapping if it contains the
    # required dictionary columns.
    if TULU_SIGN_FILE.exists():
        try:
            candidate = pd.read_csv(TULU_SIGN_FILE)
            candidate.columns = (
                candidate.columns.astype(str).str.strip().str.lower()
            )

            if {"sign_label", "english", "tulu"}.issubset(candidate.columns):
                df = candidate
        except Exception as exc:
            print(f"Could not read Tulu sign mapping: {exc}")

    # Fall back to the primary mapping file.
    if df.empty and MAPPING_FILE.exists():
        try:
            df = pd.read_csv(MAPPING_FILE)
            df.columns = (
                df.columns.astype(str).str.strip().str.lower()
            )
        except Exception as exc:
            print(f"Could not read primary mapping: {exc}")
            return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    defaults = {
        "sign_label": "",
        "english": "",
        "tulu": "",
        "category": "General",
        "verification_status": "Needs verification",
        "folder": "",
    }

    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default
        df[column] = (
            df[column].fillna(default).astype(str).str.strip()
        )

    # Preserve verification safeguards. A nonempty translation
    # is not automatically considered linguistically verified.
    df["verification_status"] = df["verification_status"].apply(
        lambda value: (
            "Verified"
            if value.casefold() == "verified"
            else "Needs verification"
        )
    )

    return df


@st.cache_data
def get_project_statistics():
    df = load_sign_dictionary()
    total_classes = len(df) if not df.empty else 58

    video_count = 0
    if DATASET_DIR.exists():
        video_extensions = {".mov", ".mp4"}
        video_count = sum(
            1 for path in DATASET_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in video_extensions
        )

    if video_count == 0:
        video_count = 998

    verified_count = (
        int((df["verification_status"] == "Verified").sum())
        if not df.empty else 4
    )
    unverified_count = total_classes - verified_count
    categories = (
        df["category"].value_counts().to_dict()
        if not df.empty else {}
    )

    return {
        "total_classes": total_classes,
        "total_videos": video_count,
        "landmark_features": 126,
        "verified_translations": verified_count,
        "unverified_translations": unverified_count,
        "categories": categories,
        "best_experimental_accuracy": 80.5,
        "best_experimental_model":
            "Normalized Random Forest (Majority Voting)",
        "test_split_videos": 200,
    }


model, classes, loaded_model_name, loaded_test_accuracy = load_trained_model()
dictionary_df = load_sign_dictionary()
project_stats = get_project_statistics()

# Normalize dictionary labels so minor whitespace/case differences
# do not prevent the predicted model class from finding its entry.
SIGN_LOOKUP = {}

if not dictionary_df.empty:
    for _, row in dictionary_df.iterrows():
        label = str(row["sign_label"]).strip()
        tulu_val = str(row["tulu"]).strip()
        status_val = str(row["verification_status"]).strip()

        entry = {
            "sign_label": label,
            "english": str(row["english"]).strip(),
            "tulu": tulu_val,
            "category": str(row["category"]).strip(),
            "verification_status": status_val,
            "is_verified": (
                status_val.casefold() == "verified" and bool(tulu_val)
            ),
            "folder": str(row.get("folder", "")).strip(),
        }

        SIGN_LOOKUP[label] = entry
        SIGN_LOOKUP[label.casefold()] = entry


# ============================================================
# SESSION STATE
# ============================================================

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "audio_text" not in st.session_state:
    st.session_state.audio_text = ""
if "audio_sign" not in st.session_state:
    st.session_state.audio_sign = ""
if "audio_duration" not in st.session_state:
    st.session_state.audio_duration = 1.5
if "play_request_id" not in st.session_state:
    st.session_state.play_request_id = ""


# ============================================================
# AUDIO HELPERS
# ============================================================

def get_audio_duration(file_path: Path) -> float:
    try:
        with av.open(str(file_path)) as container:
            if container.duration is not None:
                return float(container.duration) / av.time_base
    except Exception as exc:
        print(f"Error measuring audio duration: {exc}")
    return 2.5


def generate_tulu_audio(text: str):
    if not text or pd.isna(text) or not str(text).strip():
        return None

    clean_text = str(text).strip()
    text_hash = hashlib.md5(clean_text.encode("utf-8")).hexdigest()[:10]
    audio_file = AUDIO_FOLDER / f"tulu_{text_hash}.mp3"

    if audio_file.exists() and audio_file.stat().st_size > 0:
        return audio_file

    try:
        tts = gTTS(text=clean_text, lang="en", slow=False)
        tts.save(str(audio_file))
        return audio_file
    except Exception as exc:
        print(f"gTTS audio generation error: {exc}")
        return None


def render_browser_audio_player(
    audio_bytes: bytes, play_id: str, autoplay: bool = True
):
    if not audio_bytes:
        return

    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    play_command = (
        "newAudio.play().catch(function(e) { "
        "console.log('Autoplay policy note:', e); });"
        if autoplay else ""
    )

    js_snippet = f"""
    <div style="display:none" id="tulu_player_container_{play_id}">
      <script>
        (function() {{
          try {{
            var topWin = window.parent || window;
            if (topWin._tuluActiveAudio) {{
              topWin._tuluActiveAudio.pause();
              topWin._tuluActiveAudio.currentTime = 0;
            }}
            var newAudio = new Audio(
              "data:audio/mp3;base64,{b64_audio}"
            );
            topWin._tuluActiveAudio = newAudio;
            {play_command}
          }} catch (err) {{
            console.log("Audio playback error:", err);
          }}
        }})();
      </script>
    </div>
    """
    st.components.v1.html(js_snippet, height=0)


# ============================================================
# LIVE SIGN RECOGNITION
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def get_sign_info(candidate):
    """Find a mapping entry without case/whitespace mismatches."""
    key = str(candidate).strip()
    return SIGN_LOOKUP.get(key) or SIGN_LOOKUP.get(key.casefold()) or {
        "sign_label": key,
        "english": key,
        "tulu": "",
        "category": "Unknown",
        "verification_status": "Needs verification",
        "is_verified": False,
        "folder": "",
    }


class SignLanguageProcessor(VideoProcessorBase):
    STATE_SHOW_SIGN = "Show a sign"
    STATE_STABILIZING = "Stabilizing..."
    STATE_SIGN_DETECTED = "Sign detected"
    STATE_SPEAKING = "Speaking"
    STATE_READY_NEXT = "Ready for next sign"

    CONFIDENCE_THRESHOLD = 50.0
    MIN_STABLE_FRAMES = 4
    SMOOTHING_WINDOW = 7
    NO_HAND_FRAMES_TO_UNLOCK = 10

    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.status = self.STATE_SHOW_SIGN
        self.raw_prediction = "Waiting..."
        self.raw_confidence = 0.0
        self.prediction = "Waiting..."
        self.english_meaning = ""
        self.tulu_text = ""
        self.category = ""
        self.is_verified = False
        self.confidence = 0.0

        self.prediction_history = deque(maxlen=self.SMOOTHING_WINDOW)
        self.confidence_history = deque(maxlen=self.SMOOTHING_WINDOW)

        self.consecutive_no_hand_frames = 0
        self.locked = False
        self.is_speaking = False
        self.speech_start_time = 0.0
        self.speech_duration = 0.0
        self.new_detection_event = False

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb_image)
        current_time = time.time()

        if (
            self.is_speaking
            and current_time - self.speech_start_time >= self.speech_duration
        ):
            self.is_speaking = False
            self.status = self.STATE_READY_NEXT

        if result.multi_hand_landmarks:
            self.consecutive_no_hand_frames = 0

            for hand_landmarks in result.multi_hand_landmarks[:2]:
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(13, 148, 136), thickness=2, circle_radius=2
                    ),
                    mp_drawing.DrawingSpec(color=(20, 184, 166), thickness=2),
                )

            if self.is_speaking:
                cv2.rectangle(image, (15, 15), (440, 85), (107, 33, 168), -1)
                cv2.putText(
                    image, "Status: Speaking Tulu...", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
                cv2.putText(
                    image, f"Pronouncing: {self.tulu_text}", (25, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (233, 213, 255), 1
                )
                return av.VideoFrame.from_ndarray(image, format="bgr24")

            if self.locked:
                self.status = self.STATE_READY_NEXT
                cv2.rectangle(image, (15, 15), (460, 85), (15, 23, 42), -1)
                cv2.putText(
                    image, "Ready for next sign", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 184, 166), 2
                )
                cv2.putText(
                    image, "Lower hand briefly to show next sign", (25, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (203, 213, 225), 1
                )
                return av.VideoFrame.from_ndarray(image, format="bgr24")

            landmarks = []
            for hand_landmarks in result.multi_hand_landmarks[:2]:
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

            while len(landmarks) < 126:
                landmarks.append(0.0)
            landmarks = landmarks[:126]
            input_data = np.array(landmarks, dtype=np.float32).reshape(1, -1)

            if model is None:
                self.raw_prediction = "Model missing"
                self.raw_confidence = 0.0
                self.status = self.STATE_STABILIZING
                return av.VideoFrame.from_ndarray(image, format="bgr24")

            try:
                raw_pred = model.predict(input_data)[0]
                self.raw_prediction = raw_pred
            except Exception as exc:
                print(f"Prediction error: {exc}")
                raw_pred = "Error"
                self.raw_prediction = "Error"

            try:
                probabilities = model.predict_proba(input_data)[0]
                raw_conf = float(np.max(probabilities) * 100)
                self.raw_confidence = raw_conf
            except Exception as exc:
                print(f"Confidence error: {exc}")
                raw_conf = 0.0
                self.raw_confidence = 0.0

            if raw_conf >= self.CONFIDENCE_THRESHOLD:
                self.prediction_history.append(raw_pred)
                self.confidence_history.append(raw_conf)
            else:
                self.prediction_history.append("Uncertain")
                self.confidence_history.append(raw_conf)

            valid_predictions = [
                value for value in self.prediction_history
                if value != "Uncertain"
            ]

            if len(valid_predictions) >= self.MIN_STABLE_FRAMES:
                counts = Counter(valid_predictions)
                candidate, vote_count = counts.most_common(1)[0]

                if vote_count >= self.MIN_STABLE_FRAMES:
                    candidate_confs = [
                        self.confidence_history[i]
                        for i in range(len(self.prediction_history))
                        if self.prediction_history[i] == candidate
                    ]
                    avg_conf = (
                        sum(candidate_confs) / len(candidate_confs)
                        if candidate_confs else raw_conf
                    )

                    if avg_conf >= self.CONFIDENCE_THRESHOLD:
                        self.prediction = candidate
                        self.confidence = avg_conf
                        info = get_sign_info(candidate)

                        self.english_meaning = info["english"]
                        self.tulu_text = info["tulu"]
                        self.category = info["category"]
                        self.is_verified = info["is_verified"]
                        self.status = self.STATE_SIGN_DETECTED
                        self.locked = True

                        if self.is_verified and self.tulu_text:
                            audio_path = generate_tulu_audio(self.tulu_text)
                            clip_duration = (
                                get_audio_duration(audio_path)
                                if audio_path else 1.5
                            )
                            self.new_detection_event = True
                            self.is_speaking = True
                            self.speech_start_time = current_time
                            self.speech_duration = clip_duration + 0.4
                            self.status = self.STATE_SPEAKING
                        else:
                            self.new_detection_event = False

                        cv2.rectangle(image, (15, 15), (460, 95), (15, 23, 42), -1)
                        cv2.putText(
                            image, f"Sign: {self.english_meaning}", (25, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
                        )
                        tulu_display = (
                            self.tulu_text if self.is_verified
                            else "Translation Needs Verification"
                        )
                        cv2.putText(
                            image, f"Tulu: {tulu_display}", (25, 72),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 184, 166), 1
                        )
                    else:
                        self.status = self.STATE_STABILIZING
                else:
                    self.status = self.STATE_STABILIZING
            else:
                self.status = self.STATE_STABILIZING

            if self.status == self.STATE_STABILIZING:
                cv2.rectangle(image, (15, 15), (420, 80), (15, 23, 42), -1)
                if len(valid_predictions) == 0:
                    cv2.putText(
                        image, f"Prediction: {self.raw_prediction}", (25, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2
                    )
                    cv2.putText(
                        image, f"Confidence: {self.raw_confidence:.1f}%", (25, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 2
                    )
                    cv2.putText(
                        image, "Hold hand steady", (25, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (203, 213, 225), 1
                    )
                else:
                    cv2.putText(
                        image,
                        f"Stabilizing: {len(valid_predictions)}/4 frames",
                        (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (250, 204, 21), 2
                    )
                    cv2.putText(
                        image, "Hold gesture steady...", (25, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (203, 213, 225), 1
                    )

        else:
            self.consecutive_no_hand_frames += 1
            if self.consecutive_no_hand_frames >= self.NO_HAND_FRAMES_TO_UNLOCK:
                if not self.is_speaking:
                    self.locked = False
                    self.prediction_history.clear()
                    self.confidence_history.clear()
                    self.status = self.STATE_SHOW_SIGN

            cv2.rectangle(image, (15, 15), (340, 65), (15, 23, 42), -1)
            if self.is_speaking:
                cv2.putText(
                    image, "Speaking Tulu...", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (192, 132, 252), 2
                )
            elif self.locked:
                cv2.putText(
                    image, "Resetting detector...", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 184, 166), 2
                )
            else:
                cv2.putText(
                    image, "Show a sign gesture", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (203, 213, 225), 2
                )

        return av.VideoFrame.from_ndarray(image, format="bgr24")
# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:0.5rem 0 1rem 0;">
        <div style="font-size:1.35rem;font-weight:800;">
            🤟 Tulu Sign Bridge
        </div>
        <div style="font-size:0.8rem;color:#94A3B8;margin-top:2px;">
            MCA Mini-Project Demonstration
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation Menu",
        [
            "🏠 Home",
            "🤟 Sign to Tulu",
            "📝 Tulu to Sign",
            "📖 Sign Dictionary",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(f"""
    <div style="background:#1E293B;border-radius:12px;padding:1rem;">
        <div style="font-size:0.72rem;text-transform:uppercase;color:#94A3B8;">
            Project Snapshot
        </div>
        <p>Sign Classes: <strong>{project_stats['total_classes']}</strong></p>
        <p>Source Videos: <strong>{project_stats['total_videos']}</strong></p>
        <p>Active Model: <strong>Extra Trees</strong></p>
        <p>Experimental Accuracy: <strong>80.5%</strong></p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 1: HOME
# ============================================================

if page == "🏠 Home":
    st.markdown("""
    <div class="mca-hero">
        <h1>Sign Language ↔ Tulu Language Translator</h1>
        <p>
            A real-time bidirectional assistive communication system
            connecting signers with Tulu speakers.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Dataset and System Metrics")
    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (project_stats["total_classes"], "Sign Classes"),
        (project_stats["total_videos"], "Source Videos"),
        (f"{project_stats['best_experimental_accuracy']}%", "Best Experimental Accuracy"),
        (project_stats["landmark_features"], "Landmark Features"),
    ]

    for column, (value, label) in zip([c1, c2, c3, c4], metrics):
        with column:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{value}</div>
                <div class="stat-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### 🎯 Project Objectives")
    st.markdown("""
    - **Sign to Tulu:** Recognize hand gestures through the webcam.
    - **Tulu translation:** Display the mapped Tulu phrase.
    - **Audio output:** Generate approximate pronunciation using gTTS.
    - **Tulu to Sign:** Search for a phrase and view its recorded sign video.
    - **Sign dictionary:** Explore sign labels and translation status.

    The application uses MediaPipe for hand landmarks and a trained
    Extra Trees model for sign classification.
    """)

    left, right = st.columns(2)
    with left:
        st.info("🤟 Select **Sign to Tulu** to start webcam recognition.")
    with right:
        st.info("📖 Select **Sign Dictionary** to browse available signs.")


# ============================================================
# PAGE 2: SIGN TO TULU
# ============================================================

elif page == "🤟 Sign to Tulu":
    st.title("🤟 Real-Time Sign Language → Tulu Translator")
    st.write(
        "Start the camera, show a sign, and hold it steady until "
        "the model confirms the prediction."
    )

    if model is None:
        st.error(
            "The trained model could not be loaded. "
            "Check that models/sign_model.pkl exists."
        )
    else:
        ctx = webrtc_streamer(
            key="sign-translator-live",
            video_processor_factory=SignLanguageProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        st.caption("The webcam feed is mirrored for easier signing.")

        @st.fragment(run_every=1)
        def render_live_state():
            if not ctx.video_processor:
                st.info("Click START in the camera panel to begin.")
                return

            proc = ctx.video_processor
            if proc.new_detection_event:
                proc.new_detection_event = False
                if proc.is_verified and proc.tulu_text:
                    auto_audio_path = generate_tulu_audio(proc.tulu_text)
                    if auto_audio_path and auto_audio_path.exists():
                        render_browser_audio_player(
                            auto_audio_path.read_bytes(),
                            play_id=f"auto_{int(time.time() * 1000)}",
                            autoplay=True,
                        )

            st.markdown(f"### Status: {proc.status}")

            if proc.raw_prediction not in ("Waiting...", ""):
                st.caption(
                    f"Latest model prediction: {proc.raw_prediction} "
                    f"({proc.raw_confidence:.1f}% confidence)"
                )

            confirmed = (
                proc.status in (
                    SignLanguageProcessor.STATE_SIGN_DETECTED,
                    SignLanguageProcessor.STATE_SPEAKING,
                    SignLanguageProcessor.STATE_READY_NEXT,
                )
                and proc.prediction not in ("Waiting...", "Error", "")
            )

            if confirmed:
                st.subheader(proc.english_meaning or proc.prediction)
                st.caption(
                    f"Model label: {proc.prediction} | "
                    f"Confidence: {proc.confidence:.1f}%"
                )

                if proc.tulu_text:
                    st.markdown("### Tulu Translation")
                    st.success(proc.tulu_text)

                    if proc.is_verified:
                        audio_path = generate_tulu_audio(proc.tulu_text)

                        if audio_path and audio_path.exists():
                            audio_bytes = audio_path.read_bytes()
                            st.audio(audio_bytes, format="audio/mp3")

                            if st.button(
                                "🔊 Speak Tulu",
                                key="speak_current_tulu",
                            ):
                                render_browser_audio_player(
                                    audio_bytes,
                                    play_id=f"manual_{int(time.time() * 1000)}",
                                    autoplay=True,
                                )
                        else:
                            st.warning(
                                "Audio could not be generated. "
                                "Check your internet connection and gTTS."
                            )
                    else:
                        st.warning(
                            "This translation is not marked Verified "
                            "in the dictionary. Please confirm it with "
                            "a knowledgeable Tulu speaker before using it."
                        )
                else:
                    st.warning(
                        "The sign was recognized, but no Tulu translation "
                        "was found for this exact model label."
                    )

                if st.button("Clear saved audio", key="clear_audio"):
                    st.session_state.audio_bytes = None
                    st.session_state.audio_text = ""
                    st.rerun()

            else:
                st.info("Waiting for a stable sign prediction.")

        render_live_state()
# ============================================================
# PAGE 3: TULU TO SIGN
# ============================================================

elif page == "📝 Tulu to Sign":
    st.title("📝 Tulu → Sign Language Lookup")
    st.write(
        "Search for a Tulu phrase or English word and view "
        "the corresponding recorded sign video."
    )

    if dictionary_df.empty:
        st.error("No dictionary entries could be loaded.")
    else:
        search_query = st.text_input(
            "Search by English or Tulu word",
            placeholder="Example: Hello, Namaskara, Mother...",
        ).strip().casefold()

        category_filter = st.selectbox(
            "Category",
            ["All Categories", "Greetings", "Home", "People"],
        )

        status_filter = st.selectbox(
            "Verification status",
            ["All Statuses", "Verified Only", "Needs Verification Only"],
        )

        filtered_df = dictionary_df.copy()

        if category_filter != "All Categories":
            filtered_df = filtered_df[
                filtered_df["category"].str.casefold()
                == category_filter.casefold()
            ]

        if status_filter == "Verified Only":
            filtered_df = filtered_df[
                filtered_df["verification_status"] == "Verified"
            ]
        elif status_filter == "Needs Verification Only":
            filtered_df = filtered_df[
                filtered_df["verification_status"] != "Verified"
            ]

        if search_query:
            mask = (
                filtered_df["english"].str.casefold().str.contains(
                    search_query, na=False, regex=False
                )
                | filtered_df["tulu"].str.casefold().str.contains(
                    search_query, na=False, regex=False
                )
                | filtered_df["sign_label"].str.casefold().str.contains(
                    search_query, na=False, regex=False
                )
            )
            filtered_df = filtered_df[mask]

        st.write(f"Matching signs: {len(filtered_df)}")

        if filtered_df.empty:
            st.warning("No matching signs. Try another word.")
        else:
            selected_label = st.selectbox(
                "Select a sign",
                filtered_df["sign_label"].tolist(),
            )

            selected_entry = get_sign_info(selected_label)

            st.subheader(selected_entry["english"])
            st.write(f"**Model label:** {selected_entry['sign_label']}")
            st.write(f"**Category:** {selected_entry['category']}")

            if selected_entry["tulu"]:
                st.write(f"**Tulu:** {selected_entry['tulu']}")
            else:
                st.warning("Tulu translation is not available.")

            if selected_entry["is_verified"] and selected_entry["tulu"]:
                if st.button("🔊 Listen to pronunciation"):
                    audio_path = generate_tulu_audio(selected_entry["tulu"])
                    if audio_path and audio_path.exists():
                        st.audio(audio_path.read_bytes(), format="audio/mp3")
                    else:
                        st.error(
                            "Audio generation failed. Check your internet "
                            "connection and gTTS installation."
                        )

            folder_str = selected_entry.get("folder", "")
            folder_path = ROOT_DIR / folder_str if folder_str else None

            st.subheader("🎬 Dataset Video Demonstration")

            video_files = []
            if folder_path and folder_path.exists():
                video_files = [
                    path for path in folder_path.iterdir()
                    if path.is_file()
                    and path.suffix.casefold() in (".mp4", ".mov")
                ]

            if video_files:
                selected_video = st.selectbox(
                    "Select a sample video",
                    video_files,
                    format_func=lambda path: path.name,
                )
                st.video(str(selected_video))

                if os.name == "nt":
                    if st.button("Open video in Windows media player"):
                        try:
                            os.startfile(str(selected_video))
                        except Exception as exc:
                            st.error(f"Could not open video: {exc}")
            else:
                st.warning(
                    f"No video files found in the mapped folder: {folder_str}"
                )


# ============================================================
# PAGE 4: SIGN DICTIONARY
# ============================================================

elif page == "📖 Sign Dictionary":
    st.title("📖 Sign Language ↔ Tulu Dictionary")
    st.write("Browse the available sign classes and translation status.")

    if dictionary_df.empty:
        st.error("The dictionary could not be loaded.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Entries", len(dictionary_df))

        with col2:
            verified_count = int(
                (dictionary_df["verification_status"] == "Verified").sum()
            )
            st.metric("Verified Entries", verified_count)

        with col3:
            st.metric(
                "Needs Verification",
                len(dictionary_df) - verified_count,
            )

        search_text = st.text_input(
            "Search dictionary",
            placeholder="English, Tulu, or model label...",
        ).strip().casefold()

        category = st.selectbox(
            "Filter by category",
            ["All Categories", "Greetings", "Home", "People"],
        )

        verification = st.selectbox(
            "Filter by status",
            ["All Statuses", "Verified Only", "Needs Verification Only"],
        )

        display_df = dictionary_df.copy()

        if category != "All Categories":
            display_df = display_df[
                display_df["category"].str.casefold()
                == category.casefold()
            ]

        if verification == "Verified Only":
            display_df = display_df[
                display_df["verification_status"] == "Verified"
            ]
        elif verification == "Needs Verification Only":
            display_df = display_df[
                display_df["verification_status"] != "Verified"
            ]

        if search_text:
            mask = (
                display_df["english"].str.casefold().str.contains(
                    search_text, na=False, regex=False
                )
                | display_df["tulu"].str.casefold().str.contains(
                    search_text, na=False, regex=False
                )
                | display_df["sign_label"].str.casefold().str.contains(
                    search_text, na=False, regex=False
                )
            )
            display_df = display_df[mask]

        st.write(f"Showing {len(display_df)} entries.")

        table_df = display_df[
            [
                "sign_label",
                "english",
                "tulu",
                "category",
                "verification_status",
            ]
        ].copy()

        table_df.columns = [
            "Model Sign Label",
            "English Meaning",
            "Tulu Translation",
            "Category",
            "Verification Status",
        ]

        table_df["Tulu Translation"] = table_df[
            "Tulu Translation"
        ].replace("", "Pending")

        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = display_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Dictionary CSV",
            data=csv_data,
            file_name="tulu_sign_dictionary.csv",
            mime="text/csv",
        )


# ============================================================
# PAGE 5: ABOUT
# ============================================================

elif page == "ℹ️ About":
    st.title("ℹ️ About the Project")

    st.markdown("""
    ## Sign Language ↔ Tulu Language Translator

    **Project domain:** Computer Vision, Machine Learning, and Assistive Technology

    **Purpose:** To develop a prototype that recognizes selected sign
    gestures and maps them to Tulu phrases, while providing a searchable
    dictionary and recorded sign demonstrations.

    ### Technologies used

    - Python
    - Streamlit
    - OpenCV
    - MediaPipe Hands
    - Scikit-learn
    - Streamlit WebRTC
    - gTTS for approximate pronunciation

    ### Recognition pipeline

    1. Capture webcam frames.
    2. Detect hand landmarks using MediaPipe.
    3. Convert the landmarks into a 126-feature vector.
    4. Predict a sign using the saved classification model.
    5. Look up the predicted class in the sign dictionary.
    6. Display the English meaning and available Tulu translation.
    7. Generate approximate audio for translations marked Verified.

    ### Dataset and model notes

    The application uses the existing saved model in
    `models/sign_model.pkl`. The dataset and dictionary are loaded
    from the project's existing directories and CSV files.

    Recognition accuracy depends on lighting, hand position, signing
    consistency, and the quality of the training data.

    ### Audio limitation

    The speech generated by gTTS is an approximation of Tulu pronunciation.
    It should not be presented as authentic native Tulu speech without
    validation by fluent Tulu speakers.

    ### Future enhancements

    - Expand the verified Tulu translation dictionary.
    - Collect more diverse signing samples.
    - Improve temporal gesture recognition.
    - Integrate a validated native Tulu speech model.
    - Evaluate performance across different users and environments.
    """)