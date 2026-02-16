import streamlit as st
import whisper
import torch
import os
import smtplib
from email.message import EmailMessage
from pyannote.audio import Pipeline
from groq import Groq
from dotenv import load_dotenv
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from collections import Counter

# -------------------------------------------------
# 1️⃣ SETUP
# -------------------------------------------------
load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")
HF_KEY = os.getenv("HF_TOKEN")
EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

st.set_page_config(
    page_title="AI Live Meeting Summarizer",
    page_icon="🎙️",
    layout="wide"
)

st.markdown(
    "<h1 style='text-align: center;'>🎙️ AI Live Meeting Summarizer</h1>",
    unsafe_allow_html=True
)

if not GROQ_KEY or not HF_KEY:
    st.error("🔑 API Keys missing! Check your .env file.")
    st.stop()

client = Groq(api_key=GROQ_KEY)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# -------------------------------------------------
# 2️⃣ SIDEBAR
# -------------------------------------------------
st.sidebar.title("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Groq Model",
    ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
)

temperature = st.sidebar.slider("Creativity", 0.0, 1.0, 0.3)

whisper_model_size = st.sidebar.selectbox(
    "Whisper Model (Accuracy vs Speed)",
    ["small", "medium"]
)

if st.sidebar.button("🧹 Clear Session"):
    st.session_state.clear()
    st.rerun()

# -------------------------------------------------
# 3️⃣ LOAD MODELS (FIXED HF TOKEN)
# -------------------------------------------------
@st.cache_resource
def load_models(model_size):
    whisper_model = whisper.load_model(model_size)

    HF_KEY = os.getenv("HF_TOKEN")

    diarizer = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_KEY
    )

    return whisper_model, diarizer
whisper_model, diarization_pipeline = load_models(whisper_model_size)

# -------------------------------------------------
# 4️⃣ PDF FUNCTION
# -------------------------------------------------
def generate_pdf(content, filename="meeting_notes.pdf"):
    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    for line in content.split("\n"):
        elements.append(Paragraph(line, styles["Normal"]))
        elements.append(Spacer(1, 6))

    doc.build(elements)
    return filename

# -------------------------------------------------
# 5️⃣ CLEANING SYSTEM PROMPT
# -------------------------------------------------
system_prompt = """
Clean this transcript and correct grammar.
Keep speaker labels.
Do not change meaning.
Return fluent professional English.
"""

# -------------------------------------------------
# 6️⃣ TABS
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🎤 Record", "📝 Transcript", "📊 Analytics", "📄 Export", "📧 Email"]
)

# -------------------------------------------------
# 🎤 RECORD TAB
# -------------------------------------------------
with tab1:
    audio_data = st.audio_input("Record Meeting Segment")

    if audio_data:
        with st.spinner("⚡ Processing audio..."):

            with open("temp_audio.wav", "wb") as f:
                f.write(audio_data.read())

            # Diarization
            diarization_result = diarization_pipeline("temp_audio.wav")

            # Whisper Transcription (Auto detect + Translate to English)
            transcript_output = whisper_model.transcribe(
                "temp_audio.wav",
                task="translate",
                language=None,
                fp16=False,
                temperature=0.0,
                best_of=5,
                beam_size=5
            )

            segments = transcript_output["segments"]
            raw_transcript = ""

            for segment in segments:
                start_t = segment["start"]
                end_t = segment["end"]
                text = segment["text"]

                mid = (start_t + end_t) / 2
                speaker_name = "Speaker Unknown"

                for turn, _, speaker in diarization_result.itertracks(yield_label=True):
                    if turn.start <= mid <= turn.end:
                        speaker_name = f"Speaker {speaker.split('_')[-1]}"
                        break

                raw_transcript += f"{speaker_name}: {text.strip()}\n"

            # Clean transcript using Groq
            response = client.chat.completions.create(
                model=model_choice,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": raw_transcript}
                ],
                temperature=0
            )

            cleaned_transcript = response.choices[0].message.content
            st.session_state["transcript"] = cleaned_transcript

        st.success("✅ Transcription Complete (English + Cleaned)")

# -------------------------------------------------
# 📝 TRANSCRIPT + SUMMARY
# -------------------------------------------------
with tab2:
    if "transcript" in st.session_state:

        st.subheader("Meeting Transcript (English)")
        st.text_area("Transcript", st.session_state["transcript"], height=300)

        if st.button("✨ Generate AI Summary"):
            with st.spinner("Generating structured summary..."):

                response = client.chat.completions.create(
                    model=model_choice,
                    messages=[
                        {
                            "role": "system",
                            "content": """You are a professional AI Meeting Assistant.
Provide:
1. Executive Summary
2. Key Discussion Points
3. Decisions Made
4. Action Items
5. Risks or Concerns
6. Overall Sentiment
Use structured bullet points."""
                        },
                        {
                            "role": "user",
                            "content": st.session_state["transcript"]
                        }
                    ],
                    temperature=temperature
                )

                summary_text = response.choices[0].message.content
                st.session_state["summary"] = summary_text

                st.success("📄 AI Summary Generated")
                st.markdown(summary_text)

# -------------------------------------------------
# 📊 ANALYTICS
# -------------------------------------------------
with tab3:
    if "transcript" in st.session_state:

        transcript_text = st.session_state["transcript"]
        words = transcript_text.split()

        st.metric("Total Words", len(words))

        word_freq = Counter(words).most_common(10)
        st.subheader("Top 10 Words")
        st.write(word_freq)

        speaker_counts = {}
        for line in transcript_text.split("\n"):
            if ":" in line:
                speaker = line.split(":")[0]
                speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1

        st.subheader("Speaker Participation")
        st.bar_chart(speaker_counts)

# -------------------------------------------------
# 📄 EXPORT
# -------------------------------------------------
with tab4:
    if "transcript" in st.session_state:

        summary = st.session_state.get("summary", "")
        content = f"TRANSCRIPT:\n{st.session_state['transcript']}\n\nSUMMARY:\n{summary}"

        if st.button("Generate PDF"):
            pdf_file = generate_pdf(content)

            with open(pdf_file, "rb") as f:
                st.download_button(
                    "Download PDF",
                    f,
                    file_name="meeting_notes.pdf",
                    mime="application/pdf"
                )

        st.download_button(
            "Download TXT",
            content,
            file_name="meeting_notes.txt"
        )

# -------------------------------------------------
# 📧 EMAIL
# -------------------------------------------------
with tab5:
    if "transcript" in st.session_state:

        st.subheader("Send Meeting Notes via Email")

        receiver_email = st.text_input("Receiver Email")

        if st.button("Send Email"):

            if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
                st.error("Email credentials missing in .env file")
            elif receiver_email:

                try:
                    summary = st.session_state.get("summary", "")
                    content = f"""
TRANSCRIPT:

{st.session_state['transcript']}

----------------------------------

SUMMARY:

{summary}
"""

                    msg = EmailMessage()
                    msg["Subject"] = "Meeting Transcript & Summary"
                    msg["From"] = EMAIL_ADDRESS
                    msg["To"] = receiver_email
                    msg.set_content(content)

                    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
                        smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
                        smtp.send_message(msg)

                    st.success("✅ Email Sent Successfully!")

                except Exception as e:
                    st.error(f"Email Error: {e}")
