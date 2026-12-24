import hmac
import html
import io
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from faster_whisper import WhisperModel

from assess import PAUSE, assess
from phonemes import check_sounds

HISTORY = Path(__file__).with_name("history.json")
KEEP = 15
IST = timezone(timedelta(hours=5, minutes=30))
OWN = "Type my own"

PASSAGES = {
    "1": [
        "I have a red ball. The ball is big. I play with it in the park. My dog runs after the ball.",
        "This is my cat. She is small and white. She likes milk. She sleeps on the mat.",
    ],
    "2": [
        "We went to the market on Sunday. Mother bought fresh fruits and green vegetables. I carried the small bag home. It was a happy day.",
        "A little bird sat on our window. It had brown wings and a yellow beak. I gave it some grains. It ate them and flew away.",
    ],
    "3": [
        "Our school has a large playground with many tall trees. During the break, we sit under the shade and share our food. Sometimes we see squirrels jumping from one branch to another.",
        "Water is very useful to all of us. We drink it, cook with it and wash our clothes. We should close the tap after using it, so that no water is wasted.",
    ],
    "4": [
        "Farmers work hard throughout the year to grow our food. They plough the fields, sow the seeds and water the young plants. When the crops are ready, the whole village helps to gather the harvest.",
        "Last summer, we visited a museum in the city. We saw ancient coins, stone statues and beautiful paintings. A guide explained how people lived long ago, and we listened with great curiosity.",
    ],
    "5": [
        "Forests are home to thousands of different animals, insects and plants. They give us clean air and help to bring rain. When people cut down too many trees, many creatures lose their shelter. Protecting forests is therefore everyone's responsibility.",
        "Electricity has changed the way we live. It lights our houses, runs our machines and keeps our food fresh. However, producing it often causes pollution. By switching off lights and fans when they are not needed, each of us can make a difference.",
    ],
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


def load_history():
    try:
        return json.loads(HISTORY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_result(entry):
    """Keeps only the newest results; older ones are dropped."""
    HISTORY.write_text(json.dumps((load_history() + [entry])[-KEEP:], default=lambda x: x.item()), encoding="utf-8")


def plain(word):
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'"))


def allow_names(r, names):
    """Listed names are not counted as wrong."""
    allowed = {plain(n) for n in names.split(",")} - {""}
    before = sum(w["status"] in ("correct", "unclear") for w in r["words"])
    for w in r["words"]:
        if w["status"] == "wrong" and plain(w["word"]) in allowed:
            w["status"] = "correct"
    after = sum(w["status"] in ("correct", "unclear") for w in r["words"])
    r["accuracy"] = round(100 * after / len(r["words"]), 1) if r["words"] else 0
    if before:
        r["wcpm"] = round(r["wcpm"] * after / before)


def fluency(spoken, passage):
    """Where the long pauses were, and which words were repeated."""
    said = [s for s in spoken if plain(s["word"])]
    text = [plain(w) for w in passage.split()]
    doubled = {a for a, b in zip(text, text[1:]) if a == b}
    pauses, repeats = [], []
    for a, b in zip(said, said[1:]):
        gap = b["start"] - a["end"]
        if gap >= PAUSE:
            pauses.append(f"{gap:.1f} s between '{plain(a['word'])}' and '{plain(b['word'])}'")
        if plain(a["word"]) == plain(b["word"]) and plain(a["word"]) not in doubled:
            repeats.append(plain(a["word"]))
    return pauses, repeats


def report(r, pauses, repeats):
    """One finding and one practice tip for each skill."""
    def words(*statuses):
        return ", ".join(plain(w["word"]) for w in r["words"] if w["status"] in statuses)

    missed, unclear = words("wrong", "skipped"), words("unclear")
    return {
        "Accuracy": f"Missed or changed: {missed}. Read these slowly, then in the sentence."
                    if missed else "No words were missed or changed. Try a harder passage.",
        "Speed": f"{r['wcpm']} correct words per minute. Read the same passage again and compare.",
        "Pronunciation": f"Check these words: {unclear}. Listen to a teacher and repeat."
                         if unclear else "No words were flagged. Keep speaking clearly.",
        "Fluency": f"Long pauses: {len(pauses)}. Repeated words: {len(repeats)}. "
                   + ("Practise reading in short phrases." if pauses or repeats
                      else "The reading was smooth."),
    }


def teacher_password():
    try:
        return str(st.secrets["teacher_password"])
    except (KeyError, FileNotFoundError):
        return ""


def missed_words(records):
    count = Counter(w for r in records for w in r.get("Missed words", []))
    return [{"Word": w, "Times missed": n} for w, n in count.most_common(10)]


def dashboard(records):
    data = pd.DataFrame(records)
    measures = ["Accuracy %", "Words per minute", "Long pauses"]

    st.subheader("Student progress")
    student = st.selectbox("Student", sorted(data["Student"].unique()))
    own = data[data["Student"] == student].reset_index(drop=True)
    own.index = own.index + 1
    for measure in measures[:2]:
        st.write(f"{measure} by attempt")
        st.line_chart(own[measure])
    if len(own) < 2:
        st.caption("A trend needs at least two attempts by the same student.")

    st.subheader("Class averages")
    st.dataframe(data.groupby("Class")[measures].mean().round(1))

    st.subheader("Most missed words")
    words = missed_words(records)
    if words:
        st.dataframe(words, hide_index=True)
    else:
        st.write("No missed words recorded.")

    st.subheader("Past results")
    table = data.drop(columns=["Missed words"], errors="ignore").iloc[::-1]
    st.dataframe(table, hide_index=True)
    st.download_button("Download results", table.to_csv(index=False).encode("utf-8-sig"),
                       "reading_results.csv", "text/csv")
    st.caption(f"Based on the newest {KEEP} results. Older ones are deleted automatically.")


st.title("Reading assessment")
check_tab, teacher_tab = st.tabs(["Check reading", "Teacher dashboard"])

with check_tab:
    name = st.text_input("Student name")
    level = st.selectbox("Class", ["1", "2", "3", "4", "5", "Other"])
    ready = PASSAGES.get(level, [])
    options = [f"Passage {i}" for i in range(1, len(ready) + 1)] + [OWN]
    choice = st.selectbox("Passage", options, key=f"passage_{level}")
    if choice == OWN:
        passage = st.text_area("Type your passage")
    else:
        passage = ready[options.index(choice)]
        st.markdown(f"### {passage}")
    names = st.text_input("Names in the passage (separate with commas)")

    audio = st.audio_input("Record yourself reading the passage")
    upload = st.file_uploader("Or upload a recording", type=["wav", "mp3", "m4a"])
    source = audio or upload

    consent = st.checkbox("Consent has been obtained to record and check this student")

    if st.button("Check my reading", type="primary"):
        if not consent:
            st.error("Tick the consent box before checking.")
        elif not name.strip() or not passage.strip() or not source:
            st.error("Enter the student name, a passage and a recording.")
        else:
            with st.spinner("Listening..."):
                spoken = transcribe(source.getvalue())
            if not spoken:
                st.error("No speech was heard. Record again, closer to the microphone.")
            else:
                r = assess(passage, spoken)
                with st.spinner("Checking pronunciation..."):
                    check_sounds(source.getvalue(), r["words"])
                allow_names(r, names)
                a, b, c = st.columns(3)
                a.metric("Accuracy", f"{r['accuracy']}%")
                b.metric("Correct words per minute", r["wcpm"])
                c.metric("Long pauses", r["pauses"])

                marked = " ".join(
                    f"<span style='background:{STYLE[w['status']]};color:#111;padding:2px 4px' "
                    f"title='Heard: {html.escape(w['heard'], quote=True)}'>{html.escape(w['word'])}</span>"
                    for w in r["words"])
                st.markdown(f"<p style='font-size:1.3rem;line-height:2.2'>{marked}</p>",
                            unsafe_allow_html=True)
                st.caption("Green: correct. Yellow: check pronunciation. Red: different word. Grey: skipped.")
                if r["extras"]:
                    st.write("Extra words:", ", ".join(r["extras"]))
                scores = [{"Word": w["word"], "Sound match %": w["sound"]}
                          for w in r["words"] if "sound" in w]
                if scores:
                    st.subheader("Pronunciation by word")
                    st.dataframe(scores, hide_index=True)
                pauses, repeats = fluency(spoken, passage)
                st.subheader("Feedback")
                sections = report(r, pauses, repeats)
                for skill, text in sections.items():
                    st.markdown(f"**{skill}**")
                    st.write(text)
                    if skill == "Fluency":
                        for p in pauses:
                            st.write("- Pause of " + p)
                        if repeats:
                            st.write("Repeated: " + ", ".join(repeats))

                save_result({
                    "Date and time": datetime.now(IST).strftime("%d-%m-%Y %H:%M"),
                    "Student": name.strip(), "Class": level,
                    "Accuracy %": r["accuracy"], "Words per minute": r["wcpm"],
                    "Long pauses": r["pauses"], "Repeated words": len(repeats),
                    "Feedback": " ".join(sections.values()),
                    "Passage": passage,
                    "Missed words": [plain(w["word"]) for w in r["words"]
                                     if w["status"] in ("wrong", "skipped")],
                })

with teacher_tab:
    secret = teacher_password()
    if not secret:
        st.warning("Set teacher_password in the app secrets to open the dashboard.")
    else:
        typed = st.text_input("Teacher password", type="password")
        if typed and hmac.compare_digest(typed.encode(), secret.encode()):
            past = load_history()
            if past:
                dashboard(past)
            else:
                st.info("No results yet. Check a reading first.")
        elif typed:
            st.error("Wrong password.")
