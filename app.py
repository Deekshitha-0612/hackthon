import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import soundfile as sf
import requests
import base64
import os

########################################
# IBM Watson TTS CONFIG
########################################
IBM_TTS_API_KEY = "YOUR_IBM_TTS_API_KEY"
IBM_TTS_URL = "YOUR_IBM_TTS_URL"  # e.g. https://api.us-south.text-to-speech.watson.cloud.ibm.com

########################################
# LOAD GRANITE MODEL
########################################
@st.cache_resource
def load_granite():
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-h-1b")
    model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-1b")
    return tokenizer, model

tokenizer, granite_model = load_granite()

########################################
# TONE PROMPTS
########################################
TONE_PROMPTS = {
    "Neutral": "Rewrite the following text in a neutral, clear, factual tone while preserving meaning:\n\n",
    "Suspenseful": "Rewrite the following text in a suspenseful, tense, dramatic style while preserving meaning:\n\n",
    "Inspiring": "Rewrite the following text in an inspiring, motivational, uplifting tone while preserving meaning:\n\n",
}

########################################
# TEXT REWRITING (GRANITE)
########################################
def rewrite_text_with_granite(original_text, tone):
    messages = [
        {"role": "user", "content": TONE_PROMPTS[tone] + original_text}
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(granite_model.device)

    outputs = granite_model.generate(**inputs, max_new_tokens=350)
    rewritten = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    return rewritten.strip()

########################################
# IBM TEXT-TO-SPEECH
########################################
def generate_tts(text, voice="en-US_AllisonV3Voice"):
    tts_url = f"{IBM_TTS_URL}/v1/synthesize"
    headers = {
        "Content-Type": "application/json",
    }
    auth = ("apikey", IBM_TTS_API_KEY)

    payload = {
        "text": text,
        "voice": voice,
        "accept": "audio/mp3"
    }

    response = requests.post(tts_url, json=payload, headers=headers, auth=auth)
    response.raise_for_status()
    return response.content

########################################
# UI
########################################
st.title("🎧 EchoVerse – AI-Powered Audiobook Generator")

st.write("Convert text into expressive, natural-sounding narration.")

########################################
# TEXT INPUT
########################################
uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
user_text = st.text_area("Or paste text below:", height=200)

if uploaded_file:
    user_text = uploaded_file.read().decode("utf-8")

if not user_text.strip():
    st.stop()

########################################
# OPTIONS
########################################
tone = st.selectbox("Choose narration tone:", ["Neutral", "Suspenseful", "Inspiring"])
voice = st.selectbox(
    "Choose voice:",
    ["en-US_AllisonV3Voice", "en-US_MichaelV3Voice", "en-US_LisaV3Voice"]
)

generate_btn = st.button("Generate Audio")

########################################
# PROCESS
########################################
if generate_btn:
    with st.spinner("Rewriting text using Granite LLM..."):
        rewritten = rewrite_text_with_granite(user_text, tone)

    st.subheader("📝 Original vs Tone-Adapted Text")
    col1, col2 = st.columns(2)

    with col1:
        st.write("### Original Text")
        st.write(user_text)

    with col2:
        st.write(f"### {tone} Version")
        st.write(rewritten)

    with st.spinner("Generating audio narration..."):
        audio_bytes = generate_tts(rewritten, voice)

    st.subheader("🎵 Audio Preview")
    st.audio(audio_bytes, format="audio/mp3")

    st.download_button(
        label="⬇️ Download MP3",
        data=audio_bytes,
        file_name="echoverse_narration.mp3",
        mime="audio/mpeg"
    )

    st.success("Audio generated successfully!")
