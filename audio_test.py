import streamlit as st
from gtts import gTTS

st.title("Tulu Audio Test")

text = "Namaskara"

st.write("Text:", text)

if st.button("Generate and Play Audio"):

    tts = gTTS(
        text=text,
        lang="en",
        slow=False
    )

    audio_file = "audio/test_streamlit.mp3"

    tts.save(audio_file)

    st.success("Audio generated!")

    with open(audio_file, "rb") as f:
        audio_bytes = f.read()

    st.audio(
        audio_bytes,
        format="audio/mp3"
    )