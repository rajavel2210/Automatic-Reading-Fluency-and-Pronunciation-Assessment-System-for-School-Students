import html
import io

import streamlit as st
from faster_whisper import WhisperModel

from assess import assess, feedback
from phonemes import check_sounds

PASSAGES = {
    "The garden": "Meena has a small garden behind her house. Every morning she waters the plants. "
                  "One day she saw a bright yellow butterfly sitting on a red flower.",
    "The rain": "Dark clouds covered the sky in the afternoon. Soon the rain began to fall. "
                "The children ran outside and floated paper boats in the water.",
}
STYLE = {"correct": "#d7f0d0", "unclear": "#ffe9a8", "wrong": "#ffc9c4", "skipped": "#dddddd"}


@st.cache_resource
def load_model():
    return WhisperModel("base.en", device="cpu", compute_type="int8")


def transcribe(data):
    segments, _ = load_model().transcribe(
        io.BytesIO(data), language="en", word_timestamps=True,
        condition_on_previous_text=False, temperature=0)
    return [{"word": w.word, "start": w.start, "end": w.end, "prob": w.probability}
            for s in segments for w in s.words]


st.title("Reading assessment")
name = st.text_input("Student name")
choice = st.selectbox("Passage", list(PASSAGES) + ["Type my own"])
passage = st.text_area("Passage text") if choice == "Type my own" else PASSAGES[choice]
st.markdown(f"### {passage}")

names = st.text_input("Names in the passage (separate with commas)", "Meena")
audio = st.audio_input("Record yourself reading the passage")
upload = st.file_uploader("Or upload a recording", type=["wav", "mp3", "m4a"])
source = audio or upload

if source and passage.strip() and st.button("Check my reading", type="primary"):

    with st.spinner("Listening..."):
        spoken = transcribe(source.getvalue())
    if not spoken:
        st.error("No speech was heard. Record again, closer to the microphone.")
        st.stop()
    r = assess(passage, spoken)
    allowed = [n.strip().lower() for n in names.split(",")]
    for w in r["words"]:
        if w["word"].strip(".,!?").lower() in allowed and w["status"] == "wrong":
            w["status"] = "correct"
            r["accuracy"] = round(min(100, r["accuracy"] + 100 / len(r["words"])), 1)
    with st.spinner("Checking pronunciation..."):
        check_sounds(source.getvalue(), r["words"])
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{r['accuracy']}%")
    b.metric("Correct words per minute", r["wcpm"])
    c.metric("Long pauses", r["pauses"])

    marked = " ".join(
        f"<span style='background:{STYLE[w['status']]};color:#111;padding:2px 4px' "
        f"title='Heard: {html.escape(w['heard'], quote=True)}'>{html.escape(w['word'])}</span>"
        for w in r["words"])
    st.markdown(f"<p style='font-size:1.3rem;line-height:2.2'>{marked}</p>", unsafe_allow_html=True)
    st.caption("Green: correct. Yellow: check pronunciation. Red: different word. Grey: skipped.")
    if r["extras"]:
        st.write("Extra words:", ", ".join(r["extras"]))
    scores = [{"Word": w["word"], "Sound match %": w["sound"]} for w in r["words"] if "sound" in w]
    if scores:
        st.subheader("Pronunciation by word")
        st.dataframe(scores, hide_index=True)
    st.subheader("Feedback")
    for tip in feedback(r):
        st.write("- " + tip)

    report = "\n".join(
        [f"Student: {name}", f"Accuracy: {r['accuracy']}%", f"WCPM: {r['wcpm']}",
         f"Long pauses: {r['pauses']}"] + feedback(r))
    st.download_button("Download report", report, "reading_report.txt")
