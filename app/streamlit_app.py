import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import sounddevice as sd

import numpy as np
import tempfile
import soundfile as sf
from src.predictor import load_models, predict_from_file, predict_from_array

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Scam Call Detector",
    page_icon="🔍",
    layout="centered"
)

# LOAD MODELS ONCE
@st.cache_resource
def get_models():
    return load_models(models_dir='models')

with st.spinner("Loading AI models..."):
    scaler, vectorizer, classifier, le, model_name, whisper_model = get_models()

#  FAMILY COLORS 
family_colors = {
    'Amazon / Apple Purchase Scam'      : '#E74C3C',
    'SSA / IRS / Government Scam'       : '#C0392B',
    'Credit Card / Banking Scam'        : '#E67E22',
    'Chinese Consulate / Delivery Scam' : '#F39C12',
    'Insurance / Benefits Scam'         : '#8E44AD',
    'Utility / Electric Scam'           : '#2980B9',
    'Vehicle Warranty Scam'             : '#27AE60',
    'Student Loan Scam'                 : '#16A085',
    'Generic Robocall'                  : '#D35400',
    'Other Robocall'                    : '#7F8C8D',
}

#  RESULT DISPLAY FUNCTION
def show_results(transcript, family_name, confidence, family_probs):
    st.markdown("#### Transcript")
    st.info(transcript)

    color = family_colors.get(family_name, '#E74C3C')
    st.markdown(f"""
    <div style="
        background-color: {color};
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        color: white;
        margin: 15px 0;
    ">
        <h2 style="margin:0">⚠️ {family_name}</h2>
        <h3 style="margin:5px 0">Confidence: {confidence:.1%}</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### All Scam Family Probabilities")
    for name, prob in family_probs:
        col1, col2 = st.columns([4, 1])
        with col1:
            st.progress(float(prob), text=name)
        with col2:
            st.markdown(f"**{prob:.1%}**")

#  UI 
st.title(" Scam Call Detector")
st.markdown("#### Real-time robocall scam family classifier")
st.markdown(f"*Model: {model_name}*")
st.markdown("---")

tab1, tab2 = st.tabs([" Record Live", " Upload Audio File"])

#  TAB 1: LIVE RECORDING 
with tab1:
    st.markdown("### Record from your microphone")

    duration = st.slider(
        "Recording duration (seconds)",
        min_value=5,
        max_value=30,
        value=10
    )

    if st.button("🎙️ Start Recording", type="primary"):
        with st.spinner(f"Recording for {duration} seconds — speak now..."):
            audio = sd.rec(
                int(duration * 16000),
                samplerate=16000,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            audio = audio.flatten()

        st.success("Recording complete!")

        # save for playback
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            sf.write(tmp.name, audio, 16000)
            playback_path = tmp.name

        st.audio(playback_path)

        with st.spinner("Analyzing..."):
            try:
                transcript, family_name, confidence, family_probs = predict_from_array(
                    audio, scaler, vectorizer, classifier, le, whisper_model
                )
                show_results(transcript, family_name, confidence, family_probs)
            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                os.unlink(playback_path)

#  TAB 2: FILE UPLOAD 
with tab2:
    st.markdown("### Upload an audio file")

    uploaded = st.file_uploader(
        "Choose a .wav or .mp3 file",
        type=["wav", "mp3", "m4a"]
    )

    if uploaded:
        st.audio(uploaded)

        if st.button(" Analyze File", type="primary"):
            ext = uploaded.name.split('.')[-1]
            with tempfile.NamedTemporaryFile(suffix=f'.{ext}', delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            with st.spinner("Analyzing..."):
                try:
                    transcript, family_name, confidence, family_probs = predict_from_file(
                        tmp_path, scaler, vectorizer,
                        classifier, le, whisper_model
                    )
                    show_results(transcript, family_name, confidence, family_probs)
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    os.unlink(tmp_path)

# FOOTER 
st.markdown("---")
st.markdown(
    f"*Powered by OpenAI Whisper + {model_name} · "
    f"{len(le.classes_)} scam families*"
)







